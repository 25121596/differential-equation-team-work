"""Independent P1 triangle check of the plane-strain elasticity discretization."""

from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

if __package__:
    from .ground_truth_fvm import load_config
else:
    from ground_truth_fvm import load_config


PROJECT_DIR = Path(__file__).resolve().parents[1]


def solve_plane_strain(x, y, temperature, pressure_top, pressure_bottom, material):
    """Linear triangular FEM with a clamped left edge and pressure on the horizontal edges."""
    nx, ny = len(x), len(y)
    lam, mu = material["lambda_e"], material["mu_e"]
    beta, reference_temperature = material["beta"], material["T_ref"]
    pressure_scale = material["Cp"]
    coordinates = np.column_stack([component.ravel() for component in np.meshgrid(x, y)])
    nodes = np.arange(nx * ny).reshape(ny, nx)
    lower_left = nodes[:-1, :-1].ravel()
    lower_right = nodes[:-1, 1:].ravel()
    upper_left = nodes[1:, :-1].ravel()
    upper_right = nodes[1:, 1:].ravel()
    connectivity = np.concatenate([
        np.column_stack((lower_left, lower_right, upper_right)),
        np.column_stack((lower_left, upper_right, upper_left)),
    ])
    points = coordinates[connectivity]
    edge_1, edge_2 = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    twice_area = edge_1[:, 0] * edge_2[:, 1] - edge_2[:, 0] * edge_1[:, 1]
    opposite_edges = points[:, [2, 0, 1]] - points[:, [1, 2, 0]]
    gradients = np.stack([-opposite_edges[:, :, 1], opposite_edges[:, :, 0]], axis=2)
    gradients /= twice_area[:, None, None]

    strain_operator = np.zeros((len(connectivity), 3, 6))
    strain_operator[:, 0, 0::2] = gradients[:, :, 0]
    strain_operator[:, 1, 1::2] = gradients[:, :, 1]
    strain_operator[:, 2, 0::2] = gradients[:, :, 1]
    strain_operator[:, 2, 1::2] = gradients[:, :, 0]
    elasticity = np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])
    area = twice_area / 2
    stiffnesses = np.einsum("nij,ik,nkl,n->njl", strain_operator, elasticity, strain_operator, area)
    dofs = (2 * connectivity[:, :, None] + np.arange(2)).reshape(-1, 6)
    matrix = coo_matrix(
        (stiffnesses.ravel(), (np.repeat(dofs, 6, axis=1).ravel(), np.tile(dofs, (1, 6)).ravel())),
        shape=(2 * nx * ny, 2 * nx * ny),
    ).tocsr()

    thermal_stress = beta * (temperature.ravel()[connectivity].mean(axis=1) - reference_temperature)
    thermal_loads = (area * thermal_stress)[:, None] * strain_operator[:, :2].sum(axis=1)
    load = np.bincount(dofs.ravel(), weights=thermal_loads.ravel(), minlength=matrix.shape[0])
    for edge, traction in ((nodes[-1], -pressure_scale * pressure_top), (nodes[0], pressure_scale * pressure_bottom)):
        length_over_six = np.diff(x) / 6
        load[2 * edge[:-1] + 1] += length_over_six * (2 * traction[:-1] + traction[1:])
        load[2 * edge[1:] + 1] += length_over_six * (traction[:-1] + 2 * traction[1:])

    free = np.repeat((nodes % nx != 0).ravel(), 2)
    displacement = np.zeros(matrix.shape[0])
    displacement[free] = spsolve(matrix[free][:, free], load[free])

    strain = np.einsum("nij,nj->ni", strain_operator, displacement[dofs])
    stress = strain @ elasticity.T
    stress[:, :2] -= thermal_stress[:, None]
    stress_xx, stress_yy, stress_xy = stress.T
    stress_zz = lam * strain[:, :2].sum(axis=1) - thermal_stress
    von_mises = np.sqrt(
        ((stress_xx - stress_yy)**2 + (stress_yy - stress_zz)**2 + (stress_zz - stress_xx)**2) / 2
        + 3 * stress_xy**2
    )
    return {
        "displacement": displacement.reshape(ny, nx, 2),
        "centroids": points.mean(axis=1),
        "von_mises": von_mises,
        "strain": strain,
    }


def check_affine_solution(material):
    x = np.linspace(0, 4, 13)
    y = np.linspace(0, 0.5, 7)
    slope = 0.02
    lam, mu = material["lambda_e"], material["mu_e"]
    temp = material["T_ref"] + (lam + 2 * mu) * slope / material["beta"]
    pressure = np.full_like(x, 2 * mu * slope / material["Cp"])
    result = solve_plane_strain(x, y, np.full((len(y), len(x)), temp), pressure, pressure, material)
    expected = np.zeros((len(y), len(x), 2))
    expected[:, :, 0] = slope * x
    displacement_error = np.max(np.abs(result["displacement"] - expected))
    stress_error = np.max(np.abs(result["von_mises"] - 2 * mu * slope))
    print(f"Affine patch check: max displacement error={displacement_error:.3e}; max stress error={stress_error:.3e}")
    assert displacement_error < 1e-10
    assert stress_error < 1e-10


def main():
    material = load_config(PROJECT_DIR / "configs" / "default_config.yaml")["physics"]["solid"]
    check_affine_solution(material)
    with np.load(PROJECT_DIR / "data" / "reference_cht_corrected.npz") as reference:
        x_ref, y_ref = reference["x"], reference["y_s"]
        pressure_top = reference["p_f1"][0, :]
        pressure_bottom = reference["p_f2"][-1, :]
        interpolate_temperature = RegularGridInterpolator((y_ref, x_ref), reference["T_s"])

    print("Refinement with the same interpolated thermal and pressure loads:")
    for scale in (1, 2, 4):
        x = np.linspace(x_ref[0], x_ref[-1], (len(x_ref) - 1) * scale + 1)
        y = np.linspace(y_ref[0], y_ref[-1], (len(y_ref) - 1) * scale + 1)
        grid_x, grid_y = np.meshgrid(x, y)
        temperature = interpolate_temperature((grid_y, grid_x))
        result = solve_plane_strain(
            x, y, temperature, np.interp(x, x_ref, pressure_top),
            np.interp(x, x_ref, pressure_bottom), material,
        )
        midpoint_tip = result["displacement"][len(y) // 2, -1, 1]
        interior = result["centroids"][:, 0] >= x_ref[0] + (y_ref[-1] - y_ref[0])
        print(
            f"{len(x)} x {len(y)} nodes: tip mid-height d_y={midpoint_tip:.6f}, "
            f"max von Mises={result['von_mises'].max():.6f}, "
            f"max von Mises one thickness from clamp={result['von_mises'][interior].max():.6f}, "
            f"max |strain component|={np.max(np.abs(result['strain'])):.3f}"
        )


if __name__ == "__main__":
    main()
