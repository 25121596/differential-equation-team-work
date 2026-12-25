"""Package the current course assignment with its offline presentation assets."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
PROJECT = Path("blade_xpinn_multiphysics")
DEFAULT_OUTPUT = ROOT / "题目29_逆流冷却_课程作业.zip"
ROOT_FILES = ("README.md", "课程论文评分标准.doc", "package_assignment.py")
PROJECT_FILES = (
    "PROJECT_STATUS.md",
    "requirements.txt",
    "verify_results.py",
    "audit_training.py",
    "docs/中期答辩_数据来源与训练收敛.pdf",
    "configs/default_config.yaml",
    "data/ground_truth.npz",
    "data/reference_cht_corrected.npz",
    "docs/defense_cases.js",
    "docs/defense_presentation.md",
    "docs/defense_print.pdf",
    "docs/defense_slides.html",
    "experiments/run_ablation_study.py",
    "experiments/run_baseline_pinn.py",
    "experiments/run_tbc_optimization.py",
    "experiments/run_xpinn.py",
    "models/networks.py",
    "models/physics_losses.py",
    "models/xpinn_trainer.py",
    "outputs/ablation_controlled.npz",
    "outputs/baseline_rerun.npz",
    "outputs/baseline_results.npz",
    "outputs/figures/blade_cover.png",
    "outputs/figures/fig1_problem_setup_and_subdomains.png",
    "outputs/figures/fig2_multiphysics_field_comparison.png",
    "outputs/figures/fig3_interface_continuity_profiles.png",
    "outputs/figures/fig4_computational_efficiency_speedup.png",
    "outputs/figures/fig5_aerospace_tbc_engineering_insights.png",
    "outputs/parallel_benchmark.npz",
    "outputs/tbc_optimization.npz",
    "outputs/xpinn_model.pth",
    "outputs/xpinn_results.npz",
    "outputs/叶片热防护_印象流完整版.mp4",
    "parallel/parallel_schwarz.py",
    "report/compile_paper.bat",
    "report/paper_xpinn_multiphysics.pdf",
    "report/paper_xpinn_multiphysics.tex",
    "report/references.bib",
    "solvers/ground_truth_fvm.py",
    "solvers/validate_elastic_reference.py",
    "solvers/validate_mms.py",
    "solvers/validate_thermal_reference.py",
    "tests/test_mms_pde_residuals.py",
    "tests/test_models_and_io.py",
    "tests/test_thermal_reference.py",
    "visualization/make_ppt_figures.py",
)


def write_package(output: Path) -> int:
    members = [Path(name) for name in ROOT_FILES]
    members.extend(PROJECT / name for name in PROJECT_FILES)
    missing = [path.as_posix() for path in members if not (ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError("缺少交付文件\n" + "\n".join(f"  {name}" for name in missing))
    if output.resolve() in {(ROOT / path).resolve() for path in members}:
        raise ValueError("输出路径与待打包文件重合")

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".zip.tmp", delete=False) as handle:
        pending = Path(handle.name)
    try:
        with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive:
            for path in members:
                archive.write(ROOT / path, arcname=path.as_posix())
        with ZipFile(pending) as archive:
            corrupt = archive.testzip()
        if corrupt is not None:
            raise OSError(f"ZIP 校验失败：{corrupt}")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    return len(members)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成可离线使用的课程作业 ZIP。")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="ZIP 输出路径")
    output = parser.parse_args().output.absolute()
    try:
        count = write_package(output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"已生成 {output}（{count} 个文件）")


if __name__ == "__main__":
    main()
