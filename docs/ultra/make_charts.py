"""Draw the RVC-Ultra benchmark charts from the JSON files in docs/ultra/data.

    python docs/ultra/make_charts.py

Needs matplotlib. Writes PNGs next to this script.
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

BG, PANEL, GRID = "#0b0a1a", "#13112a", "#2a2650"
TEXT, MUTED = "#ecebff", "#9d97d4"
OFFICIAL, ULTRA, ACCENT = "#5b5a7a", "#38f0ff", "#ff4fd8"

for name in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Micro Hei"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [name, "DejaVu Sans"]
        break
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 12,
})


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def title(fig, main, sub):
    fig.text(0.04, 0.95, main, fontsize=19, fontweight="bold", color=TEXT, va="top")
    fig.text(0.04, 0.885, sub, fontsize=11, color=MUTED, va="top")


def save(fig, name):
    fig.savefig(HERE / name, dpi=160)
    plt.close(fig)
    print("wrote", name)


def speedup_overview(base, stages, bench, graph):
    med = statistics.median
    long_name = next(k for k in stages["stages"] if "long" in k)
    short_name = next(k for k in stages["stages"] if "short" in k)
    st = stages["stages"]
    again = stages["reexport"]
    new_long = med([r[1] for r in graph["official_default"]]) / med([r[1] for r in graph["ultra"]])
    web = graph["webui_session_5s_60s"]
    rows = [
        ("新长度 60 秒音频 vs 官方默认", new_long, "默认"),
        ("打开后转 5 秒 + 60 秒 vs 官方默认", med(web["convert_off"]) / med(web["convert_on"]), "默认"),
        ("只改音高再导出 · 5 秒", med(again[short_name]["off"]) / med(again[short_name]["on"]), "使用"),
        ("只改音高再导出 · 60 秒", med(again[long_name]["off"]) / med(again[long_name]["on"]), "使用"),
        ("合成环节 · 60 秒", st[long_name]["median"]["off"]["synthesis"] / st[long_name]["median"]["on"]["synthesis"], "细节"),
        ("M4A 批量导出 10 条（配合工作台）",
         bench["m4a_batch_10_short"]["before"] / bench["m4a_batch_10_short"]["after"], "使用"),
        ("60 秒音频 · 单条转换", med(base["long"]["batch_o"]) / med(base["long"]["batch_u"]), "基准"),
        ("6 条整批转换", base["convert"]["o_med"] / base["convert"]["u_med"], "基准"),
        ("5 秒音频 · 单条转换", med(base["short"]["batch_o"]) / med(base["short"]["batch_u"]), "基准"),
        ("整次运行（含启动）", base["wall"]["o_med"] / base["wall"]["u_med"], "基准"),
        ("启动到就绪", base["ready"]["o_med"] / base["ready"]["u_med"], "基准"),
    ]
    rows.sort(key=lambda r: r[1])
    colors = {"默认": "#ffd166", "使用": ACCENT, "细节": "#8b7bff", "基准": ULTRA}

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    fig.subplots_adjust(left=0.33, right=0.93, top=0.83, bottom=0.08)
    title(fig, "RVC-Ultra 比官方快多少", "倍数 = 官方用时 ÷ Ultra 用时 · 1.0 = 一样快 · RTX 5060 Laptop 8 GB · 2026-12-11")
    for y, (label, ratio, kind) in enumerate(rows):
        color = colors[kind] if ratio >= 1.05 else OFFICIAL
        ax.barh(y, ratio, color=color, height=0.62)
        ax.text(ratio + 0.05, y, f"×{ratio:.2f}", va="center", fontsize=13, fontweight="bold", color=color)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=TEXT)
    ax.axvline(1.0, color=TEXT, lw=1.2, ls="--", alpha=0.6)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.15)
    ax.grid(axis="y", visible=False)
    fig.text(0.33, 0.02, "黄 = 对比官方默认设置   青 = 整条链基准   紫 = 单个环节   品红 = 使用场景   灰 = 持平",
             fontsize=10, color=MUTED)
    save(fig, "speedup-overview.png")


def versus_default(graph):
    med = statistics.median
    labels = ["5 秒\n（第 1 条）", "60 秒\n（第 1 条）", "5 秒\n（第 2 条）", "60 秒\n（第 2 条）"]
    full = [r for r in graph["official_default"] if len(r) == 4]
    arms = [("官方默认（CUDA Graph 开）", full, "#ffd166"),
            ("官方（CUDA Graph 关）", graph["official_eager"], OFFICIAL),
            ("RVC-Ultra", graph["ultra"], ULTRA)]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.15)
    title(fig, "对比官方默认设置：一次转 4 段不同长度的录音",
          "官方默认每遇到新长度就重新录制 CUDA Graph 并一直占着显存；8 GB 显卡上第 4 段溢出到内存 · 纵轴对数刻度")
    width = 0.26
    for j, (name, runs, color) in enumerate(arms):
        values = [med(r[i] for r in runs) for i in range(4)]
        xs = [i + (j - 1) * width for i in range(4)]
        ax.bar(xs, values, width, color=color, label=name)
        for x, v in zip(xs, values):
            ax.text(x, v * 1.12, f"{v:.1f}" if v >= 1 else f"{v:.2f}", ha="center", va="bottom", fontsize=10,
                    color=color, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(0.1, 1500)
    ax.set_ylabel("秒（对数）")
    ax.set_xticks(range(4), labels, color=TEXT)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=10, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    save(fig, "vs-official-default.png")


def baseline_runs(base):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.12, wspace=0.32)
    title(fig, "基准：整条转换链（每次全新进程）", "RVC 配音工作台批量模式里只换内核 · 官方此时 CUDA Graph 关 · 4 组交替 · 横线是中位数")
    panels = [("short", "5 秒短音频 · 每条", "秒"), ("long", "60 秒长音频 · 每条", "秒"), ("convert", "整批 6 条合计", "秒")]
    for ax, (key, label, unit) in zip(axes, panels):
        part = base[key]
        o = part.get("o") or part["batch_o"]
        u = part.get("u") or part["batch_u"]
        if key in ("short", "long"):
            o = [v / 3 for v in o]
            u = [v / 3 for v in u]
        for x, values, color in ((0, o, OFFICIAL), (1, u, ULTRA)):
            ax.scatter([x] * len(values), values, s=70, color=color, zorder=3, edgecolor=BG)
            m = statistics.median(values)
            ax.hlines(m, x - 0.25, x + 0.25, color=color, lw=3)
            ax.text(x + 0.3, m, f"{m:.2f}", va="center", color=color, fontweight="bold")
        ratio = statistics.median(o) / statistics.median(u)
        ax.set_title(f"{label}   ×{ratio:.2f}", color=TEXT, fontsize=13, pad=10)
        ax.set_xticks([0, 1], ["官方 RVC", "RVC-Ultra"], color=TEXT)
        ax.set_xlim(-0.6, 1.8)
        ax.set_ylabel(unit)
        ax.set_ylim(0, max(o + u) * 1.2)
    save(fig, "baseline-runs.png")


def stage_breakdown(stages):
    names = list(stages["stages"])
    fig, axes = plt.subplots(1, len(names), figsize=(12, 5.4))
    axes = [axes] if len(names) == 1 else axes
    fig.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.12, wspace=0.35)
    title(fig, "细节：每个环节各花多少时间", "官方（CUDA Graph 关）/ Ultra 各 4 个进程交替、每进程 3 次，取中位数 · 单位毫秒")
    parts = [("content", "内容特征（HuBERT+索引）", "#7a6cff"), ("pitch", "音高（RMVPE）", "#38f0ff"),
             ("synthesis", "合成（生成器+声码器）", "#ff4fd8")]
    for ax, name in zip(axes, names):
        part = stages["stages"][name]
        med = part["median"]
        for x, arm in enumerate(("off", "on")):
            bottom = 0
            for key, label, color in parts:
                ms = med[arm][key] * 1000
                ax.bar(x, ms, bottom=bottom, color=color, alpha=0.55 if arm == "off" else 1.0, width=0.55,
                       label=label if x == 0 else None, edgecolor=BG)
                if ms > med["off"]["total"] * 1000 * 0.06:
                    ax.text(x, bottom + ms / 2, f"{ms:.0f}", ha="center", va="center", fontsize=10, color=BG,
                            fontweight="bold")
                bottom += ms
            ax.text(x, bottom * 1.02, f"{med[arm]['total'] * 1000:.0f} ms", ha="center", va="bottom",
                    color=TEXT, fontweight="bold")
        ratio = med["off"]["total"] / med["on"]["total"]
        ax.set_title(f"{part['seconds']:.0f} 秒音频   总计 ×{ratio:.2f}", color=TEXT, fontsize=13, pad=10)
        ax.set_xticks([0, 1], ["官方 RVC", "RVC-Ultra"], color=TEXT)
        ax.set_ylim(0, med["off"]["total"] * 1000 * 1.18)
        ax.set_ylabel("毫秒")
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.98, 0.97), ncol=3,
               fontsize=10, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    save(fig, "stage-breakdown.png")


def usage(stages, bench):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.14, wspace=0.3)
    title(fig, "使用：日常操作里省下的时间", "左：同一段录音只改音高再导出   右：M4A 批量导出（RVC 配音工作台 1.11.3）")
    ax = axes[0]
    names = list(stages["reexport"])
    for i, name in enumerate(names):
        again = stages["reexport"][name]
        off, on = statistics.median(again["off"]) * 1000, statistics.median(again["on"]) * 1000
        ax.bar(i - 0.18, off, 0.34, color=OFFICIAL)
        ax.bar(i + 0.18, on, 0.34, color=ACCENT)
        ax.text(i - 0.18, off, f"{off:.0f}", ha="center", va="bottom", color=MUTED)
        ax.text(i + 0.18, on, f"{on:.0f}\n×{off / on:.2f}", ha="center", va="bottom", color=ACCENT, fontweight="bold")
    ax.set_xticks(range(len(names)), [f"{stages['stages'][n]['seconds']:.0f} 秒音频" for n in names], color=TEXT)
    ax.set_ylabel("毫秒")
    ax.set_ylim(0, max(statistics.median(stages["reexport"][n]["off"]) for n in names) * 1000 * 1.35)
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=OFFICIAL), plt.Rectangle((0, 0), 1, 1, color=ACCENT)],
              labels=["官方：每次重算", "Ultra：复用这段录音的分析"], loc="upper left", fontsize=9,
              facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    ax = axes[1]
    m4a = bench["m4a_batch_10_short"]
    ax.bar([0, 1], [m4a["before"], m4a["after"]], color=[OFFICIAL, ACCENT], width=0.55)
    for x, v in ((0, m4a["before"]), (1, m4a["after"])):
        ax.text(x, v, f"{v:.2f} 秒", ha="center", va="bottom", color=TEXT, fontweight="bold")
    ax.set_title(f"10 条短音频导出 M4A   ×{m4a['before'] / m4a['after']:.2f}", color=TEXT, fontsize=13, pad=10)
    ax.set_xticks([0, 1], ["转完再编码", "边转边编码"], color=TEXT)
    ax.set_ylabel("秒")
    ax.set_ylim(0, m4a["before"] * 1.25)
    ax.grid(axis="x", visible=False)
    save(fig, "usage.png")


def quality(base):
    q = base["quality"]
    rows = [("官方 vs 官方\n（同样设置跑两次）", q["off_vs_off"], OFFICIAL),
            ("Ultra vs 官方", q["ultra_vs_off"], ULTRA),
            ("Ultra vs Ultra\n（同样设置跑两次）", q["ultra_vs_ultra"], OFFICIAL)]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.74, bottom=0.2)
    title(fig, "音质：和官方听不出区别", "对数梅尔频谱平均差（dB，越小越像）· Ultra 与官方的差 = 官方自己跑两次的差")
    for x, (label, v, color) in enumerate(rows):
        ax.bar(x, v, color=color, width=0.55)
        ax.text(x, v, f"{v:.3f} dB", ha="center", va="bottom", color=TEXT, fontweight="bold")
    ax.set_xticks(range(3), [r[0] for r in rows], color=TEXT)
    ax.set_ylim(0, max(r[1] for r in rows) * 1.3)
    ax.set_ylabel("dB")
    ax.grid(axis="x", visible=False)
    save(fig, "quality.png")


def main():
    base, stages, bench = load("baseline.json"), load("stages.json"), load("workbench.json")
    graph = load("default_graph.json")
    speedup_overview(base, stages, bench, graph)
    versus_default(graph)
    baseline_runs(base)
    stage_breakdown(stages)
    usage(stages, bench)
    quality(base)


if __name__ == "__main__":
    main()
