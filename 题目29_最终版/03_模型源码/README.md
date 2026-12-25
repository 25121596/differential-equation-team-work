# 六子域 XPINN · 模型与训练复现

第 14 组　张子辰（组长）、钟子恒、周长江

所有命令从本目录运行。实测环境为 Windows、Python 3.14.6、PyTorch 2.15.0+cpu、NumPy 2.5.3、SciPy 1.18.1、Matplotlib 3.11.2、PyYAML 6.0.3。不同平台的浮点结果和耗时可能变化。

## 无需训练即可检查

    python -m pip install -r requirements.txt
    python verify_results.py
    python audit_training.py
    python summary.py
    python -B -m unittest discover -s tests -v
    python solvers/validate_mms.py

verify_results.py 从原预测场计算论文的主表、界面差、固定任务时间和涂层扫描结果。audit_training.py 加载主模型复算总损失、核对预测。summary.py 核对全部 8,015 条损失及十套终点权重，按组报告统计。配点坐标.csv 来自训练器，五组训练对照.csv 保留有场误差的检查点。

## 复跑五组收敛实验

    python experiments/run_convergence.py --out replay
    python summary.py replay
    python draw.py replay

不带目录运行 python draw.py 可从随附数据重绘论文图 4，图片输出到 outputs/convergence.png。单次试跑可加 --seed 29，完整统计需要种子 29 至 33 全部跑完。每个进程单线程 CPU。800 步余弦退火后保存一支微调终点，同时恢复微调前的网络状态，沿用 Adam 状态和最低学习率再训练 800 步，执行第二支微调。每组所有优化完成后才载入参考场。每次微调独立启动 L-BFGS，迭代上限 40，使用强 Wolfe 线搜索。

outputs/convergence 下 s29 至 s33 各有一份 CSV 和两个权重文件。stage 为 Adam 或 LBFGS，steps 是已完成的 Adam 更新数。iterations 和 calls 为微调迭代数和闭包求值次数。loss 是 pde + bc + cht_int + 30 xpinn_int + 40 mass + 20 stab + 30 enthalpy。七项依次对应域内方程、外边界、流固界面、切口、质量通量、横向速度、焓流。err_ 列为相对 L2 比值，乘 100 得百分数，空白表示该步没有做场评估。Tglob 是拼接温度，Ts 是固体温度，1 和 2 对应热侧和冷侧。标准差用 n−1 作分母。

## 归档主模型和其他实验

论文表 1 的原模型为 outputs/xpinn_model.pth，预测与更新前的 Adam 记录在 xpinn_results.npz。原训练未保存初始种子，用权重复现单次结果。五组独立复跑不含原模型。表 1 基线用 baseline_results.npz 的预测对当前参考重算。data/ground_truth.npz 仅为历史对照，主评估统一使用 data/reference_cht_corrected.npz。训练按默认材料参数和几何实现，热阻特征使用标称导热率对 2.0 和 0.2。参数扫描由独立求解器完成。

    python experiments/run_xpinn.py --checkpoint outputs/xpinn_model.pth --output replay/check.npz
    python experiments/run_baseline_pinn.py --output replay/base.npz
    python experiments/run_ablation_study.py --output replay/ablation.npz
    python parallel/parallel_schwarz.py --output replay/timing.npz
    python visualization/make_ppt_figures.py --output-dir replay/figures

models/networks.py 定义网络和热阻特征，physics_losses.py 实现微分算子，xpinn_trainer.py 生成配点并组合损失。固定工作量计时每个子域执行两轮，每轮 75 步。首次初始化与训练同步分别计时。
