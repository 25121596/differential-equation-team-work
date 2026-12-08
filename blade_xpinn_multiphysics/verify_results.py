"""Recompute course-report results from the archived arrays, without training."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parent
DEMO_CASES = PROJECT / "docs" / "defense_cases.js"


def archive(path):
    with np.load(PROJECT / path, allow_pickle=False) as data:
        return dict(data)


def relative_l2(field, reference):
    field, reference = np.asarray(field), np.asarray(reference)
    if field.shape != reference.shape:
        raise ValueError(f"Field and reference shapes differ: {field.shape}, {reference.shape}")
    return np.linalg.norm(field - reference) / np.linalg.norm(reference)


def check_numbers(label, numbers, published, places):
    actual = [f"{number:.{places}f}" for number in numbers]
    if actual != published.split():
        raise ValueError(f"{label}: calculated {actual}, report lists {published}")
    print(f"{label}  {' / '.join(actual)}")


def verify_fields(reference):
    xpinn = archive("outputs/xpinn_results.npz")
    baseline = archive("outputs/baseline_results.npz")
    baseline_fields = ("u_pred", "T_f1_pred", "T_s_pred")
    reference_fields = ("u_f1", "T_f1", "T_s", "T_global")
    baseline_errors = [
        relative_l2(baseline[key], reference[target])
        for key, target in zip(baseline_fields, reference_fields)
    ]
    xpinn_errors = [
        relative_l2(xpinn[f"{key}_pred"], reference[key])
        for key in reference_fields
    ]
    np.testing.assert_allclose(
        xpinn_errors,
        [xpinn[key] for key in ("err_u1", "err_T1", "err_Ts", "err_Tglob")],
        rtol=1e-6,
    )
    check_numbers("基线相对误差（%）", np.array(baseline_errors) * 100, "79.49 56.89 78.41", 2)
    check_numbers("XPINN 相对误差（%）", np.array(xpinn_errors) * 100, "6.40 5.31 9.97 6.43", 2)

    interface_errors = [
        relative_l2(xpinn[f"{side}_q_s"], xpinn[f"{side}_q_f"])
        for side in ("top", "bottom")
    ]
    check_numbers("热侧/冷侧界面热流相对差（%）", np.array(interface_errors) * 100, "1.19 0.47", 2)
    return xpinn


def verify_parallel():
    benchmark = archive("outputs/parallel_benchmark.npz")
    np.testing.assert_array_equal(benchmark["worker_counts"], [1, 2, 6])
    seconds = np.median(benchmark["times_seconds"], axis=1)
    speedup = seconds[0] / seconds[-1]
    check_numbers("1/2/6 进程训练与切口同步中位耗时（秒）", seconds, "5.040 2.764 1.229", 3)
    check_numbers("六进程加速比", [speedup], "4.10", 2)
    check_numbers(
        "1/2/6 进程首次启动与初始化（秒）",
        benchmark["setup_times_seconds"][:, 0], "2.02 2.24 2.54", 2,
    )


def coating_demo():
    sweep = archive("outputs/tbc_optimization.npz")
    kappa, alloy, surface = (sweep[key] for key in ("kappa_tbc", "T_alloy_max", "T_surface_max"))
    if len(kappa) != 8 or np.any(np.diff(kappa) <= 0) or not np.isfinite([kappa, alloy, surface]).all():
        raise ValueError("The coating demo requires eight finite cases in conductivity order.")
    low = np.flatnonzero(np.isclose(kappa, 0.2)).item()
    high = np.flatnonzero(np.isclose(kappa, 2.0)).item()
    changes = [100 * (1 - alloy[low] / alloy[high]), 100 * (surface[low] / surface[high] - 1)]
    check_numbers("涂层导热率比 2.0 → 0.2：合金降幅/热面升幅（%）", changes, "38.6 10.2", 1)
    cases = [
        dict(kappa=float(k), alloyPeak=float(a), surfacePeak=float(s))
        for k, a, s in zip(kappa, alloy, surface)
    ]
    return sweep, "window.DEFENSE_COATING_CASES = " + json.dumps(cases, indent=2) + ";\n"


def verify():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-demo-data", action="store_true", help="Export the coating cases for the offline slides.")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    reference = archive("data/reference_cht_corrected.npz")
    xpinn = verify_fields(reference)
    verify_parallel()
    sweep, javascript = coating_demo()

    cut = int(np.abs(reference["x"] - 2).argmin())
    solid_temp, solid_y = xpinn["T_s_pred"][:, cut], reference["y_s"]
    boundary = float(sweep["y_transition"])
    coating_fraction = (solid_y[-1] - boundary) / (solid_y[-1] - solid_y[0])
    interface_temp = np.interp(boundary, solid_y, solid_temp)
    drop_fraction = (solid_temp[-1] - interface_temp) / (solid_temp[-1] - solid_temp[0])
    check_numbers("剖面涂层厚度比例/固体温降比例（%）", [100 * coating_fraction, 100 * drop_fraction], "30 77", 0)

    if args.refresh_demo_data:
        DEMO_CASES.write_text(javascript, encoding="utf-8")
    if DEMO_CASES.read_text(encoding="utf-8") != javascript:
        raise ValueError("The offline coating demo differs from the archived scan.")
    print("离线演示的八组参数与计算档案一致。")


if __name__ == "__main__":
    verify()
