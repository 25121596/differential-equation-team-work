"""Render the five course-report figures from archived numerical and model outputs."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / "outputs/figures"

INK = "#152740"
MUTED = "#536477"
GRID = "#dde5ec"
PAPER = "#ffffff"
HOT = "#bd4825"
COLD = "#087986"
TITANIUM = "#aab8c6"

VELOCITY = LinearSegmentedColormap.from_list(
    "counterflow", ["#17365d", "#317da3", "#e4eef4", "#fff8ee", "#ee8a53", "#9c301a"],
)
TEMPERATURE = LinearSegmentedColormap.from_list(
    "heat-path", ["#10243b", "#125f83", "#479a9d", "#eed3a2", "#ef854a", "#a42e1e"],
)
ERROR = LinearSegmentedColormap.from_list(
    "error", ["#fbfcff", "#dce6ed", "#a4adbc", "#68577d", "#402346"],
)

FONTS = {font.name for font in font_manager.fontManager.ttflist}
CJK = next(
    (name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC",
                       "PingFang SC", "SimHei", "WenQuanYi Zen Hei") if name in FONTS),
    "sans-serif",
)
plt.rcParams.update({
    "font.family": CJK,
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlesize": 17,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "legend.frameon": False,
    "figure.facecolor": PAPER,
    "savefig.facecolor": PAPER,
})


def load_archive(relative_path):
    with np.load(PROJECT / relative_path) as archive:
        return dict(archive)


def evaluation_data():
    ref = load_archive("data/reference_cht_corrected.npz")
    xp = load_archive("outputs/xpinn_results.npz")
    if xp["reference_name"].item() != "reference_cht_corrected.npz":
        raise ValueError("Reevaluate the checkpoint against reference_cht_corrected.npz before plotting")
    return ref, xp


def save_figure(fig, name, output_dir=OUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved: {path}")


def heading(fig, title, subtitle):
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.957, 0.957], transform=fig.transFigure,
                              color=INK, lw=1.2))
    fig.text(0.04, 0.935, title, fontsize=25, weight="bold", va="top")
    fig.text(0.04, 0.858, subtitle, fontsize=14, color=MUTED, va="top")


def chart(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    for location in ("left", "bottom"):
        ax.spines[location].set_color(TITANIUM)
    ax.tick_params(colors=MUTED, length=3, width=0.8, pad=3)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)


def flow_band(ax, bottom, top, left_color, right_color):
    weight = np.linspace(0, 1, 400)[None, :, None]
    row = (1 - weight) * np.array(to_rgb(left_color)) + weight * np.array(to_rgb(right_color))
    ax.imshow(row, extent=(0, 4, bottom, top), origin="lower", aspect="auto", zorder=0)


def arrow(ax, start, end, color, size=23, width=3.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=size,
                                 linewidth=width, color=color, shrinkA=0, shrinkB=0,
                                 capstyle="round", zorder=3))


def generate_figure_1(output_dir=OUT_DIR):
    fig = plt.figure(figsize=(11.6, 5.7))
    heading(fig, "逆流双通道与六子域 XPINN",
            "两条流道夹持带热障涂层的固体，沿流向切开三个物理域")
    ax = fig.add_axes([0.048, 0.13, 0.905, 0.63])
    ax.set(xlim=(-1.1, 5.12), ylim=(-1.16, 1.76))
    ax.axis("off")

    flow_band(ax, 0.5, 1.5, "#fbcfba", "#fff0e3")
    flow_band(ax, -1, 0, "#e3f3f6", "#acdfeb")
    ax.add_patch(Rectangle((0, 0), 4, 0.35, color="#263d55", linewidth=0))
    ax.add_patch(Rectangle((0, 0.35), 4, 0.15, color="#f7b66e", linewidth=0))
    ax.add_patch(Rectangle((0, -1), 4, 2.5, edgecolor=INK, fill=False, linewidth=1.25))
    ax.hlines([0, 0.5], 0, 4, color=INK, lw=1.1)
    ax.plot([2, 2], [-1, 1.51], color=PAPER, lw=3.2, zorder=4)
    ax.plot([2, 2], [-1, 1.54], color=INK, lw=1.5, ls=(0, (3, 2.4)), zorder=5)
    ax.text(2, 1.6, "人工切口  $x=2$", ha="center", va="bottom", fontsize=14, weight="bold")

    for center, suffix in ((1, "L"), (3, "R")):
        ax.text(center, 1.22, rf"$\Omega_{{f1,{suffix}}}$", ha="center", va="center",
                fontsize=21, color=HOT, weight="bold")
        ax.text(center, 0.17, rf"$\Omega_{{s,{suffix}}}$", ha="center", va="center",
                fontsize=18, color=PAPER)
        ax.text(center, -0.73, rf"$\Omega_{{f2,{suffix}}}$", ha="center", va="center",
                fontsize=21, color=COLD, weight="bold")
        arrow(ax, (center - 0.58, 0.89), (center + 0.58, 0.89), HOT)
        arrow(ax, (center + 0.58, -0.39), (center - 0.58, -0.39), COLD)

    for x in (0.29, 1.68, 2.32, 3.71):
        arrow(ax, (x, 0.63), (x, -0.12), "#a05736", size=12, width=1.25)

    ax.text(-0.13, 1.15, "燃气入口", color=HOT, ha="right", fontsize=16, weight="bold")
    ax.text(-0.13, 0.93, r"$\theta=1$", color=HOT, ha="right", fontsize=14)
    ax.text(4.13, -0.60, "冷气入口", color=COLD, ha="left", fontsize=16, weight="bold")
    ax.text(4.13, -0.83, r"$\theta=0$", color=COLD, ha="left", fontsize=14)
    ax.plot([4, 4.12], [0.425, 0.425], color=HOT, lw=1.2)
    ax.text(4.16, 0.425, "热障涂层", color=HOT, va="center", fontsize=14)
    ax.plot([4, 4.12], [0.165, 0.165], color=INK, lw=1.2)
    ax.text(4.16, 0.165, "合金基底", color=INK, va="center", fontsize=14)
    ax.text(-0.13, 0.5, "$y=0.5$", ha="right", va="center", fontsize=13, color=MUTED)
    ax.text(-0.13, 0, "$y=0$", ha="right", va="center", fontsize=13, color=MUTED)

    fig.text(0.045, 0.056, r"流固界面   $\theta_f=\theta_s$，$q_f=q_s$",
             fontsize=15, weight="bold", va="center")
    fig.text(0.955, 0.056, "橙色细箭头表示跨层热流",
             color=MUTED, fontsize=13, ha="right", va="center")
    save_figure(fig, "fig1_problem_setup_and_subdomains.png", output_dir)


def heatmap_bar(fig, mappable, x_start, y, width, ticks):
    ax = fig.add_axes([x_start, y, width, 0.013])
    colorbar = fig.colorbar(mappable, cax=ax, orientation="horizontal", ticks=ticks)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=2, pad=1.5, labelsize=11.5, colors=MUTED)


def generate_figure_2(output_dir=OUT_DIR):
    ref, xp = evaluation_data()
    fig = plt.figure(figsize=(11.6, 8.0))
    heading(fig, "同一网格上的速度与温度重构",
            "每列从上至下对照数值参考、XPINN 预测及点对点绝对误差")
    fields = (
        ("u_f1", "y_f1", "u1", r"热侧轴向速度 $u_1$", VELOCITY),
        ("u_f2", "y_f2", "u2", r"冷侧轴向速度 $u_2$", VELOCITY),
        ("T_global", "y_global", "Tglob", r"全域温度 $\theta$", TEMPERATURE),
    )
    velocities, temperatures = fields[:2], fields[2:]
    max_velocity = max(np.abs(values).max()
                       for key, *_ in velocities
                       for values in (ref[key], xp[f"{key}_pred"]))
    vel_bound = np.ceil(max_velocity * 10) / 10
    t_values = np.r_[ref["T_global"].ravel(), xp["T_global_pred"].ravel()]
    t_bounds = (np.floor(t_values.min() * 10) / 10, np.ceil(t_values.max() * 10) / 10)
    error_bounds = [
        np.ceil(max(np.abs(xp[f"{key}_pred"] - ref[key]).max() for key, *_ in group) * 20) / 20
        for group in (velocities, temperatures)
    ]

    grid = fig.add_gridspec(3, 3, left=0.15, right=0.96, top=0.736, bottom=0.211,
                            wspace=0.23, hspace=0.22)
    mapped = {}
    axes = []
    for col, (field, y, error_key, label, cmap) in enumerate(fields):
        reference, prediction = ref[field], xp[f"{field}_pred"]
        group = int(col == 2)
        low, high = t_bounds if group else (-vel_bound, vel_bound)
        column = []
        for row, values in enumerate((reference, prediction, np.abs(prediction - reference))):
            ax = fig.add_subplot(grid[row, col])
            column.append(ax)
            mapped[row, col] = ax.pcolormesh(
                ref["x"], ref[y], values, shading="nearest",
                cmap=ERROR if row == 2 else cmap,
                vmin=0 if row == 2 else low,
                vmax=error_bounds[group] if row == 2 else high,
                rasterized=True,
            )
            if row == 1:
                ax.axvline(2, color=INK, alpha=0.55, ls=(0, (3, 2)), lw=1)
            if group:
                ax.hlines([0, 0.5], 0, 4, color=PAPER, lw=0.8, alpha=0.8)
            ax.set(xlim=(0, 4), ylim=(ref[y][0], ref[y][-1]))
            ax.set_yticks([ref[y][0], 0.5 * (ref[y][0] + ref[y][-1]), ref[y][-1]]
                          if not group else [-1, 0.5, 1.5])
            ax.set_xticks([0, 1, 2, 3, 4], labels=[0, 1, 2, 3, 4] if row == 2 else [])
            for spine in ax.spines.values():
                spine.set(color=TITANIUM, linewidth=0.65)
            ax.tick_params(axis="both", labelsize=11.5, length=2.5, pad=2.5, colors=MUTED)
        axes.append(column)
        center = 0.5 * (column[0].get_position().x0 + column[0].get_position().x1)
        fig.text(center, 0.799, label, ha="center", va="center", fontsize=16, weight="bold")
        fig.text(center, 0.767, rf"相对 $L_2$ 误差  {xp[f'err_{error_key}']:.2%}",
                 ha="center", va="center", color=COLD, fontsize=14, weight="bold")

    for row, label in enumerate(("参考解", "XPINN", "绝对误差")):
        position = axes[0][row].get_position()
        fig.text(0.04, 0.5 * (position.y0 + position.y1), label,
                 fontsize=15, weight="bold", va="center")
    fig.text(0.972, 0.191, "$x$", fontsize=12, color=MUTED, va="center")
    fig.text(0.107, 0.743, "$y$", fontsize=12, color=MUTED, va="center")

    vleft = axes[0][0].get_position().x0
    vwidth = axes[1][0].get_position().x1 - vleft
    tleft = axes[2][0].get_position().x0
    twidth = axes[2][0].get_position().width
    fig.text(0.04, 0.127, "场值色标", fontsize=12.5, weight="bold")
    fig.text(0.04, 0.061, "误差色标", fontsize=12.5, weight="bold")
    heatmap_bar(fig, mapped[0, 0], vleft, 0.127, vwidth, [-vel_bound, 0, vel_bound])
    heatmap_bar(fig, mapped[0, 2], tleft, 0.127, twidth, [t_bounds[0], 0.5, t_bounds[1]])
    heatmap_bar(fig, mapped[2, 0], vleft, 0.061, vwidth, [0, error_bounds[0]])
    heatmap_bar(fig, mapped[2, 2], tleft, 0.061, twidth, [0, error_bounds[1]])
    save_figure(fig, "fig2_multiphysics_field_comparison.png", output_dir)


def generate_figure_3(output_dir=OUT_DIR):
    ref, xp = evaluation_data()
    fig = plt.figure(figsize=(11.6, 6.2))
    heading(fig, "涂层内的温度梯度与流固热流",
            "跨层观察温度变化，沿流向比较同一界面两侧的 Fourier 热流")
    grid = fig.add_gridspec(2, 2, left=0.088, right=0.958, top=0.744, bottom=0.12,
                            width_ratios=(1.14, 1), wspace=0.29, hspace=0.56)
    profile = fig.add_subplot(grid[:, 0])
    chart(profile)
    middle = np.argmin(np.abs(ref["x"] - 2))
    profile.axvspan(-1, 0, color="#e9f6f8", zorder=0)
    profile.axvspan(0, 0.35, color="#edf0f4", zorder=0)
    profile.axvspan(0.35, 0.5, color="#fbe0c1", zorder=0)
    profile.axvspan(0.5, 1.5, color="#fff1e8", zorder=0)
    for region in ("f2", "s", "f1"):
        y = ref[f"y_{region}"]
        first = region == "f2"
        profile.plot(y, ref[f"T_{region}"][:, middle], color=INK, lw=2.7,
                     label="数值参考" if first else None)
        profile.plot(y, xp[f"T_{region}_pred"][:, middle], color=HOT, ls=(0, (3, 2)), lw=2.3,
                     label="XPINN" if first else None)
    profile.set(xlim=(-1, 1.5), ylim=(-0.05, 1.08), xlabel=r"横向坐标 $y$",
                ylabel=r"温度 $\theta$")
    profile.set_title(rf"温度截面  $x={ref['x'][middle]:.3f}$", loc="left", pad=10,
                      weight="bold")
    profile.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), ncol=1, handlelength=1.7)
    for x, label, c in ((-0.55, "冷通道", COLD), (0.13, "合金", INK),
                        (0.43, "涂层", HOT), (1.03, "热通道", HOT)):
        profile.text(x, 1.031, label, ha="center", va="center", color=c, fontsize=11.5)

    q_min = np.floor(min(xp[f"{side}_q_{medium}"].min()
                         for side in ("top", "bottom") for medium in ("f", "s")) * 20) / 20
    q_max = np.ceil(max(xp[f"{side}_q_{medium}"].max()
                        for side in ("top", "bottom") for medium in ("f", "s")) * 20) / 20
    for row, (side, name, y) in enumerate((("top", "热侧界面", 0.5),
                                          ("bottom", "冷侧界面", 0))):
        ax = fig.add_subplot(grid[row, 1])
        chart(ax)
        x, q_f, q_s = xp["interface_x"], xp[f"{side}_q_f"], xp[f"{side}_q_s"]
        jump = np.linalg.norm(q_f - q_s) / np.linalg.norm(q_f)
        ax.fill_between(x, q_f, q_s, color="#e3c0a5", alpha=0.65)
        ax.plot(x, q_f, label="流体侧", lw=2.55, color=COLD)
        ax.plot(x, q_s, label="固体侧", lw=2.2, ls=(0, (3, 2)), color=HOT)
        ax.axvline(2, color=TITANIUM, ls=(0, (2, 2)), lw=1.05, zorder=0)
        ax.set(xlim=(0, 4), ylim=(q_min, q_max), ylabel=r"热流 $q_y$")
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_yticks([-0.75, -0.65, -0.55])
        ax.set_title(fr"{name}  $y={y:g}$", loc="left", pad=8, weight="bold")
        ax.text(1.0, 1.08, f"相对差  {jump:.2%}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=13, color=COLD, weight="bold")
        if row == 0:
            ax.legend(loc="upper center", bbox_to_anchor=(0.49, 1.56), ncol=2,
                      handlelength=1.9, columnspacing=1.2)
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(r"流向坐标 $x$")
    save_figure(fig, "fig3_interface_continuity_profiles.png", output_dir)


def generate_figure_4(output_dir=OUT_DIR):
    ref, xp = evaluation_data()
    base = load_archive("outputs/baseline_results.npz")
    par = load_archive("outputs/parallel_benchmark.npz")
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 5.5))
    fig.subplots_adjust(left=0.084, right=0.96, bottom=0.164, top=0.70, wspace=0.53)
    heading(fig, "同网格误差下降，固定工作量并行缩时",
            "左、中为主实验，右为独立 Schwarz 切口交换基准")
    loss, errors, parallel = axes
    chart(loss)
    chart(errors, "x")
    chart(parallel)

    if "loss_history" in xp:
        history = xp["loss_history"]
        loss.semilogy(np.arange(1, len(history) + 1), history, color=COLD, lw=2.85)
        loss.fill_between(np.arange(1, len(history) + 1), history, history.min() * 0.8,
                          color="#e4f3f5")
        loss.set_ylabel("总损失（对数刻度）")
    else:
        loss.text(0.5, 0.5, "无训练历史", ha="center", va="center", transform=loss.transAxes)
    loss.set(title="Adam 训练轨迹", xlabel="训练步数")
    loss.set_xticks([0, 400, 800])

    categories = (r"热侧 $u_1$", r"热侧 $\theta_1$", r"固体 $\theta_s$")
    baseline = [np.linalg.norm(base[key] - ref[field]) / np.linalg.norm(ref[field]) * 100
                for key, field in (("u_pred", "u_f1"), ("T_f1_pred", "T_f1"), ("T_s_pred", "T_s"))]
    predicted = [xp[f"err_{key}"] * 100 for key in ("u1", "T1", "Ts")]
    y = np.array([2, 1, 0])
    errors.hlines(y, predicted, baseline, color=GRID, lw=3)
    errors.scatter(baseline, y, s=43, color=TITANIUM, label="基线", zorder=3)
    errors.scatter(predicted, y, s=52, color=COLD, label="XPINN", zorder=3)
    for loc, old, new in zip(y, baseline, predicted):
        errors.text(old + 2, loc, f"{old:.2f}", fontsize=11, va="center", color=MUTED)
        errors.text(new, loc + 0.24, f"{new:.2f}", fontsize=11, ha="left", color=COLD,
                    weight="bold")
    errors.set(title="同网格预测误差", xlabel=r"相对 $L_2$ 误差（%）",
               xlim=(0, 101), ylim=(-0.4, 2.48))
    errors.set_xticks([0, 25, 50, 75, 100])
    errors.set_yticks(y, categories)
    errors.legend(loc="lower center", bbox_to_anchor=(0.48, 1.11), ncol=2,
                  handletextpad=0.35, columnspacing=1.0)

    workers = (1, 2, 6)
    times = np.array([float(par[key]) for key in ("t_seq", "t_par_2", "t_par_6")])
    speedup = times[0] / times[-1]
    bars = parallel.bar(np.arange(len(times)), times, color=[TITANIUM, "#68abb7", COLD],
                        width=0.55, zorder=3)
    parallel.bar_label(bars, labels=[f"{time:.2f}" for time in times], padding=5,
                       fontsize=13, weight="bold", color=INK)
    parallel.set(title="训练与同步计时", ylabel="中位用时（秒）", xlabel="CPU 进程数",
                 ylim=(0, times.max() * 1.25))
    parallel.set_xticks(np.arange(len(workers)), workers)
    parallel.text(0.98, 0.95, f"{speedup:.2f}×",
                  transform=parallel.transAxes, va="top", ha="right",
                  color=COLD, weight="bold", fontsize=24)
    save_figure(fig, "fig4_computational_efficiency_speedup.png", output_dir)


def generate_figure_5(output_dir=OUT_DIR):
    tbc = load_archive("outputs/tbc_optimization.npz")
    fig, (layer, cooling) = plt.subplots(1, 2, figsize=(11.6, 5.55))
    fig.subplots_adjust(left=0.09, right=0.954, bottom=0.15, top=0.726, wspace=0.27)
    heading(fig, "涂层改变温降位置：基底降温，热面升温",
            "峰值温度来自同一换热模型的两组参数扫描")
    ks = tbc["kappa_tbc"]
    alloy, surface = tbc["T_alloy_max"], tbc["T_surface_max"]
    re = tbc["re_cooling"]
    nominal_k = float(tbc["nominal_kappa_tbc"])
    k_position = np.argmin(np.abs(ks - nominal_k))
    alloy_drop = 1 - alloy[k_position] / alloy[-1]
    surface_gain = surface[k_position] / surface[-1] - 1
    cooling_drop = 1 - tbc["re_T_alloy"][-1] / tbc["re_T_alloy"][0]

    for ax in (layer, cooling):
        chart(ax)
        ax.set_ylim(0.15, 1.06)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

    layer.fill_between(ks, alloy, surface, color="#e8f2f5", zorder=0)
    layer.plot(ks, surface, ls=(0, (3, 2)), marker="s", lw=2.5, markersize=5,
               color=HOT, label="热面峰温")
    layer.plot(ks, alloy, marker="o", lw=2.8, markersize=6, color=COLD, label="基底峰温")
    layer.set_xscale("log")
    layer.axvline(nominal_k, ls=(0, (3, 2)), color=TITANIUM, lw=1.15, zorder=0)
    layer.scatter([nominal_k, nominal_k], [alloy[k_position], surface[k_position]],
                  s=112, facecolors=PAPER, edgecolors=[COLD, HOT], lw=2.3, zorder=4)
    layer.set_xlim(ks.min() / 1.12, ks.max() * 1.1)
    layer.xaxis.set_major_locator(FixedLocator([0.05, 0.2, 0.5, 2]))
    layer.set_xticklabels(["0.05", "0.2", "0.5", "2.0"])
    layer.xaxis.set_minor_locator(NullLocator())
    layer.set(title="改变涂层导热率", xlabel=r"涂层导热率比 $K_c$",
              ylabel="最高无量纲温度")
    layer.text(0.46, 0.653, f"基底  −{alloy_drop:.1%}", color=COLD,
               fontsize=14, weight="bold", transform=layer.transAxes)
    layer.text(0.46, 0.735, f"热面  +{surface_gain:.1%}", color=HOT,
               fontsize=14, weight="bold", transform=layer.transAxes)
    layer.text(0.46, 0.569, f"$K_c$  {ks[-1]:.1f} → {nominal_k:g}", color=MUTED,
               fontsize=12, transform=layer.transAxes)

    cooling.plot(re, tbc["re_T_surface"], ls=(0, (3, 2)), marker="s", lw=2.5,
                 markersize=5, color=HOT, label="热面峰温")
    cooling.plot(re, tbc["re_T_alloy"], marker="o", lw=2.8, markersize=6,
                 color=COLD, label="基底峰温")
    cooling.set_xlim(re.min() - 7, re.max() + 7)
    cooling.set_xticks(re)
    cooling.set(title="改变冷侧输运参数", xlabel=r"$Re_2$（同步调整 $Pe_2$）")
    cooling.text(0.56, 0.44, f"基底  −{cooling_drop:.1%}", color=COLD,
                 fontsize=14, weight="bold", transform=cooling.transAxes)
    cooling.text(0.56, 0.345, rf"$K_c={nominal_k:g}$", color=MUTED,
                 fontsize=12, transform=cooling.transAxes)
    cooling.legend(loc="upper right", bbox_to_anchor=(1, 0.79), handlelength=1.8)
    save_figure(fig, "fig5_aerospace_tbc_engineering_insights.png", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR, help="Directory for the five PNG figures.")
    args = parser.parse_args()
    generate_figure_1(args.output_dir)
    generate_figure_2(args.output_dir)
    generate_figure_3(args.output_dir)
    generate_figure_4(args.output_dir)
    generate_figure_5(args.output_dir)
