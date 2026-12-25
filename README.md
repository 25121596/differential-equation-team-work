# 逆流冷却下的叶片热防护

《微分方程》课程小组作业 · 题目 29　流固热多物理场耦合的域分解 PINN 并行求解

**同一块叶片，为什么合金内部变冷，热侧表面却更热？**

热气和冷气沿相反方向流动，中间的低导热涂层把温降集中在薄层内。我们从流动、传热和热弹性方程出发，将三层截面沿流向分成六个子域，用界面温度和热流将各子域的解接起来。

[中期答辩追问与损失曲线](blade_xpinn_multiphysics/docs/中期答辩_数据来源与训练收敛.pdf) · [课程论文](blade_xpinn_multiphysics/report/paper_xpinn_multiphysics.pdf) · [离线答辩](blade_xpinn_multiphysics/docs/defense_slides.html) · [1 分 48 秒宣传片](blade_xpinn_multiphysics/outputs/叶片热防护_印象流完整版.mp4) · [逐页讲稿](blade_xpinn_multiphysics/docs/defense_presentation.md) · [实验结果与数据](blade_xpinn_multiphysics/PROJECT_STATUS.md)

![热气与冷气反向流动，中间为复合固体。三层各沿流向一分为二，构成六子域。](blade_xpinn_multiphysics/outputs/figures/fig1_problem_setup_and_subdomains.png)

## 三项结果

| 从方程到结果 | 小组做出的发现 |
| --- | --- |
| [六子域重建流场与温度场](blade_xpinn_multiphysics/outputs/figures/fig2_multiphysics_field_comparison.png) | 全域温度相对误差为 **6.43%**。与同网格基线相比，热侧轴向速度误差由 **79.49%** 降至 **6.40%**。 |
| [切口交换并行](blade_xpinn_multiphysics/outputs/figures/fig4_computational_efficiency_speedup.png) | 相同六子域局部训练与同步任务从 **5.040 秒**缩短到 **1.229 秒**，六个 CPU 进程带来 **4.10 倍**加速。 |
| [涂层两侧的温度响应](blade_xpinn_multiphysics/outputs/figures/fig5_aerospace_tbc_engineering_insights.png) | 涂层导热率比由 2.0 降至 0.2，**合金峰温下降 38.6%，热面峰温上升 10.2%**。 |

## 现场答辩与交接

解压后打开[离线答辩](blade_xpinn_multiphysics/docs/defense_slides.html)。方向键翻页，F 键切换全屏，点击图表可放大。首页可播放完整版宣传片，第 11 页可以逐档查看 8 个已计算涂层工况。讲稿提供小组接讲时间点。

需要静态投影时可打开[12 页横版答辩备用 PDF](blade_xpinn_multiphysics/docs/defense_print.pdf)。

提交前，将实际小组、成员和学号填入[论文封面源码](blade_xpinn_multiphysics/report/paper_xpinn_multiphysics.tex)。在作业根目录运行以下命令，更新 PDF 和交接 ZIP。论文编译可通过环境变量 `TECTONIC_BIN` 指定程序路径。

```powershell
./blade_xpinn_multiphysics/report/compile_paper.bat
python package_assignment.py
```

## 核对归档结果

在作业根目录用 PowerShell 运行。核对脚本直接从归档数组计算正文指标，并检查离线演示的 8 组数值。

```powershell
python -m pip install -r blade_xpinn_multiphysics/requirements.txt
python blade_xpinn_multiphysics/verify_results.py
python -B -m unittest discover -s blade_xpinn_multiphysics/tests -v
python blade_xpinn_multiphysics/solvers/validate_mms.py
python blade_xpinn_multiphysics/solvers/validate_elastic_reference.py
```

## 另存复现

参考解、保存权重的复算和归档图重绘可写入同一个复现目录。图表由原实验归档重绘。

```powershell
$repro = (New-Item -ItemType Directory -Force -Path ./复现记录).FullName
python blade_xpinn_multiphysics/solvers/validate_thermal_reference.py --output (Join-Path $repro 'reference_cht_corrected.npz')
python blade_xpinn_multiphysics/experiments/run_xpinn.py --checkpoint blade_xpinn_multiphysics/outputs/xpinn_model.pth --reference (Join-Path $repro 'reference_cht_corrected.npz') --output (Join-Path $repro 'xpinn_recomputed.npz')
python blade_xpinn_multiphysics/visualization/make_ppt_figures.py --output-dir (Join-Path $repro 'figures')
```

基线训练、受控消融、CPU 计时和涂层参数扫描可单独运行。沿用上面的 `$repro`。

```powershell
python blade_xpinn_multiphysics/experiments/run_baseline_pinn.py --output (Join-Path $repro 'baseline_rerun.npz')
python blade_xpinn_multiphysics/experiments/run_ablation_study.py --output (Join-Path $repro 'ablation_rerun.npz')
python blade_xpinn_multiphysics/parallel/parallel_schwarz.py --output (Join-Path $repro 'parallel_rerun.npz')
python blade_xpinn_multiphysics/experiments/run_tbc_optimization.py --output (Join-Path $repro 'tbc_rerun.npz')
```

省去 `run_xpinn.py` 的 `--checkpoint` 参数可从头训练，模型权重会与指定的结果文件保存在同一目录。论文中的训练及同步耗时取原实验平台三次测量的中位数，首次启动与初始化单独计时。
