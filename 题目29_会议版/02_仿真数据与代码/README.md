# 题目 29 · 仿真数据与生成方法

第 14 组　张子辰（组长）、钟子恒、周长江

本组自建二维稳态无量纲算例。没有下载数据集或使用实机测量。直接打开“全域温度场.csv”可读 6,640 个点，列为流向坐标 x、横向坐标 y、无量纲温度 theta。下述命令在本目录执行。

    python -m pip install -r requirements.txt
    python generate.py

程序从 configs/default_config.yaml 读入几何、物性、网格和边界设定。两通道 Re=50，Pr=0.71，Pe=35.5。入口平均速度分别为 +1 和 −1，对应温度 1 和 0。先用压力投影解速度和压力，再用迎风离散和分介质面导通系数求温度。流固两侧共享温度节点。仿真完成后才读取存档，逐项输出形状和最大绝对差。

## 文件与指标

- data/reference_cht_corrected.npz 是论文主评价数据，与模型目录同名文件一致。replay/reference.npz 是重新生成的 19 个数组。坐标 x、y_f1、y_s、y_f2、y_global 分别对应流向、热侧、固体、冷侧、拼接截面。场数组的第一维对应 y，第二维对应 x。
- u、v、p 分别为流向速度、横向速度、压力，后缀 f1 和 f2 表示热侧与冷侧，每场 30 × 80。mass_err_f1 和 mass_err_f2 是进出口体积流量差百分数。
- T_f1、T_s、T_f2 依次为热、固、冷温度。固体为 25 × 80。T_global 从下到上拼接，去掉两条重复界面，形状 83 × 80。
- replay/full.npz 还包含旧式有限差分弹性计算，论文附录的弹性校核单独采用三角形有限元。outputs 中 03、04、05 是独立校核记录，03 的算子检查程序在模型目录。05 的 Saved reference 段对照历史离散，主评价取 Corrected reference 段。
- outputs/tbc_optimization.npz 和 08、09 两档细化数据是解析通道速度驱动的独立传热扫描。10 开头的表给出三档网格的峰温变化率。扫描不使用神经网络预测。

## 独立检查和参数扫描

    python solvers/validate_thermal_reference.py
    python solvers/validate_elastic_reference.py
    python experiments/run_tbc_optimization.py --refinement 1 --output replay/grid1.npz
    python experiments/run_tbc_optimization.py --refinement 2 --output replay/grid2.npz
    python experiments/run_tbc_optimization.py --refinement 4 --output replay/grid4.npz

对每个网格分别计算 100 × (峰温在 Kc=0.2 时的值 / 峰温在 Kc=2 时的值 − 1)。合金取 y≤0.35 的节点，热面取 y=0.5。每个峰值独立求取。

## 会议版补充

主讲第 2、8、18 页和备查第 20、25 页使用解析通道速度驱动的传热求解。下列脚本独立求两种材料、三档网格的温度场，检查合金和热面峰温与扫描记录一致，并导出最高分辨率的两套温度场。

    python paired_fields.py

outputs/paired_fields.npz 中，uniform 表示 Kc = 2.0 的均质对照，coated 表示 Kc = 0.2 的低导热涂层，两者均为 97 × 317 的固体场；T_uniform 和 T_coated 为 329 × 317 的全域场。x、y 分别为流向坐标和固体厚度坐标。脚本在 x = 2 处对 y = 0.35 线性插值。用热面温度减去分界温度，再除以热面与冷面温差，得到 76.47%。独立积分 1/Ks 得到 76.43%。前者来自二维方程，后者来自一维近似。

仿真目录只需数值计算库。第 11 页展示的单点残差是网络自动微分结果，复算入口在模型目录的 point_example.py。
