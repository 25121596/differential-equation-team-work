"""Fixed-workload parallel benchmark for local Schwarz PINN training.

The six subdomains exchange Dirichlet traces across the artificial x cut.
Each process keeps its assigned networks and Adam state throughout a run.
This benchmark times local PDE training and trace exchange.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import multiprocessing as mp
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models.networks import FourierMLP
from models.physics_losses import FluidPDEResidual, SolidPDEResidual


class SubdomainSolver:
    def __init__(self, bounds, operator, is_fluid, split_x):
        self.operator = operator
        self.is_fluid = is_fluid
        x_min, x_max, y_min, y_max = bounds
        self.model = FourierMLP(
            in_dim=2,
            out_dim=4 if is_fluid else 3,
            hidden_layers=[48, 48, 48],
            fourier_dim=24,
            fourier_scale=0.2,
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

        grid_x = torch.linspace(x_min + 0.05, x_max - 0.05, 16)
        grid_y = torch.linspace(y_min + 0.05, y_max - 0.05, 12 if is_fluid else 10)
        x, y = torch.meshgrid(grid_x, grid_y, indexing="ij")
        self.interior = torch.stack((x.flatten(), y.flatten()), dim=1).requires_grad_()
        interface_y = torch.linspace(y_min, y_max, 15)
        self.interface = torch.stack((torch.full_like(interface_y, split_x), interface_y), dim=1)

    def train(self, epochs, target):
        target = torch.as_tensor(target) if target is not None else None
        for _ in range(epochs):
            self.optimizer.zero_grad(set_to_none=True)
            self.interior.grad = None
            residuals = self.operator(self.interior, self.model(self.interior))
            loss = torch.cat(residuals, dim=1).square().sum(dim=1).mean()
            if target is not None:
                loss = loss + 10.0 * (self.model(self.interface) - target).square().mean()
            loss.backward()
            self.optimizer.step()

        with torch.no_grad():
            return self.model(self.interface).numpy()


def subdomain_definitions(config):
    geometry = config["geometry"]
    fluid = config["physics"]["fluid"]
    solid = config["physics"]["solid"]
    operators = (
        FluidPDEResidual(Re=fluid["Re_1"], Pe=fluid["Pe_1"]),
        SolidPDEResidual(
            kappa_alloy=solid["kappa_alloy"],
            kappa_tbc=solid["kappa_tbc"],
            y_trans=solid["y_transition"],
            delta=solid["delta_transition"],
            lambda_e=solid["lambda_e"],
            mu_e=solid["mu_e"],
            beta=solid["beta"],
            T_ref=solid["T_ref"],
        ),
        FluidPDEResidual(Re=fluid["Re_2"], Pe=fluid["Pe_2"]),
    )
    x_min, split_x, x_max = (geometry[key] for key in ("x_min", "x_split", "x_max"))
    definitions = []
    for domain, operator in zip(("f1", "s", "f2"), operators):
        y_bounds = geometry[f"y_{domain}_min"], geometry[f"y_{domain}_max"]
        for x_bounds in ((x_min, split_x), (split_x, x_max)):
            definitions.append((x_bounds + y_bounds, operator, domain != "s", split_x))
    return definitions


def initialize_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def reset_worker(assignments, seed):
    global local_solvers
    local_solvers = {}
    for subdomain_id, definition in assignments:
        torch.manual_seed(seed + subdomain_id)
        local_solvers[subdomain_id] = SubdomainSolver(*definition)


def train_worker(epochs, targets):
    return {
        subdomain_id: solver.train(epochs, targets.get(subdomain_id))
        for subdomain_id, solver in local_solvers.items()
    }


def benchmark_workers(definitions, workers, rounds, epochs, repeats, seed):
    context = mp.get_context("spawn")
    measured_times = []
    setup_times = []
    final_traces = None
    interface_jumps = None
    with ExitStack() as stack:
        executors = [
            stack.enter_context(ProcessPoolExecutor(
                max_workers=1, mp_context=context, initializer=initialize_worker
            ))
            for _ in range(workers)
        ]
        indexed = list(enumerate(definitions))
        for _ in range(repeats):
            started = perf_counter()
            futures = [
                executor.submit(reset_worker, indexed[index::workers], seed)
                for index, executor in enumerate(executors)
            ]
            for future in futures:
                future.result()
            setup_times.append(perf_counter() - started)

            started = perf_counter()
            traces = {}
            round_jumps = []
            for _ in range(rounds):
                targets = {subdomain_id ^ 1: trace for subdomain_id, trace in traces.items()}
                futures = [executor.submit(train_worker, epochs, targets) for executor in executors]
                traces = {}
                for future in futures:
                    traces.update(future.result())
                round_jumps.append([
                    np.sqrt(np.mean((traces[index] - traces[index + 1]) ** 2))
                    for index in (0, 2, 4)
                ])
            measured_times.append(perf_counter() - started)

            ordered_traces = [traces[index] for index in range(len(definitions))]
            if final_traces is not None:
                for actual, expected in zip(ordered_traces, final_traces):
                    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
            final_traces = ordered_traces
            interface_jumps = np.asarray(round_jumps)
    return measured_times, setup_times, interface_jumps, final_traces


def execute_benchmark(output, rounds=2, epochs=75, repeats=3, seed=2026):
    with (PROJECT_ROOT / "configs" / "default_config.yaml").open(encoding="utf-8") as config_file:
        definitions = subdomain_definitions(yaml.safe_load(config_file))
    worker_counts = (1, 2, 6)
    times = []
    setup_times = []
    reference_traces = None
    for workers in worker_counts:
        measured, setup, jumps, traces = benchmark_workers(
            definitions, workers, rounds, epochs, repeats, seed
        )
        if reference_traces is None:
            reference_traces = traces
        for actual, expected in zip(traces, reference_traces):
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
        times.append(measured)
        setup_times.append(setup)
        print(f"{workers} processes | training rounds: {measured} s | setup: {setup} s", flush=True)

    t_seq, t_two, t_six = np.median(times, axis=1)
    s_two, s_six = t_seq / t_two, t_seq / t_six
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        t_seq=t_seq, t_par_2=t_two, t_par_6=t_six,
        speedup_2=s_two, speedup_6=s_six,
        eff_2=100 * s_two / 2, eff_6=100 * s_six / 6,
        worker_counts=worker_counts, times_seconds=times, setup_times_seconds=setup_times,
        interface_jump_rms=jumps, rounds=rounds, epochs_per_round=epochs, repetitions=repeats,
        seed=seed, worker_torch_threads=1, logical_cpu_count=os.cpu_count(),
        torch_version=str(torch.__version__),
    )
    print(f"Median relative speedup: 1 process 1.00x, 2 processes {s_two:.2f}x, 6 processes {s_six:.2f}x")
    print(f"Interface RMS jumps (hot, solid, cold) by round:\n{jumps}")
    print(f"Saved benchmark results to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--epochs-per-round", type=int, default=75)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "parallel_benchmark.npz")
    arguments = parser.parse_args()
    if min(arguments.rounds, arguments.epochs_per_round, arguments.repeats) < 1:
        parser.error("rounds, epochs per round, and repeats must be positive")
    execute_benchmark(
        arguments.output, arguments.rounds, arguments.epochs_per_round, arguments.repeats, arguments.seed
    )
