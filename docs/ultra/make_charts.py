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

for name in ("Segoe UI", "Helvetica Neue", "Arial"):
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
        ("60 s take of a new length, vs official default", new_long, "default"),
        ("Open, then convert 5 s + 60 s, vs official default", med(web["convert_off"]) / med(web["convert_on"]), "default"),
        ("Re-export with new pitch · 5 s", med(again[short_name]["off"]) / med(again[short_name]["on"]), "usage"),
        ("Re-export with new pitch · 60 s", med(again[long_name]["off"]) / med(again[long_name]["on"]), "usage"),
        ("Synthesis stage · 60 s", st[long_name]["median"]["off"]["synthesis"] / st[long_name]["median"]["on"]["synthesis"], "stage"),
        ("M4A batch export, 10 clips (with RVC Studio)",
         bench["m4a_batch_10_short"]["before"] / bench["m4a_batch_10_short"]["after"], "usage"),
        ("60 s clip · single conversion", med(base["long"]["batch_o"]) / med(base["long"]["batch_u"]), "baseline"),
        ("Batch of 6 clips", base["convert"]["o_med"] / base["convert"]["u_med"], "baseline"),
        ("5 s clip · single conversion", med(base["short"]["batch_o"]) / med(base["short"]["batch_u"]), "baseline"),
        ("Whole run incl. start-up", base["wall"]["o_med"] / base["wall"]["u_med"], "baseline"),
        ("Start-up to ready", base["ready"]["o_med"] / base["ready"]["u_med"], "baseline"),
    ]
    rows.sort(key=lambda r: r[1])
    colors = {"default": "#ffd166", "usage": ACCENT, "stage": "#8b7bff", "baseline": ULTRA}

    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    fig.subplots_adjust(left=0.33, right=0.93, top=0.83, bottom=0.08)
    title(fig, "How much faster is RVC-Ultra", "Speed-up = official time ÷ Ultra time · 1.0 = same speed · RTX 5060 Laptop 8 GB · 2026-12-11")
    for y, (label, ratio, kind) in enumerate(rows):
        color = colors[kind] if ratio >= 1.05 else OFFICIAL
        ax.barh(y, ratio, color=color, height=0.62)
        ax.text(ratio + 0.05, y, f"×{ratio:.2f}", va="center", fontsize=13, fontweight="bold", color=color)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=TEXT)
    ax.axvline(1.0, color=TEXT, lw=1.2, ls="--", alpha=0.6)
    ax.set_xlim(0, max(r[1] for r in rows) * 1.15)
    ax.grid(axis="y", visible=False)
    fig.text(0.04, 0.02, "yellow = vs official defaults   cyan = whole-chain baseline   violet = single stage   magenta = everyday use   grey = no change",
             fontsize=10, color=MUTED)
    save(fig, "speedup-overview.png")


def versus_default(graph):
    med = statistics.median
    labels = ["5 s\n(take 1)", "60 s\n(take 2)", "5 s\n(take 3)", "60 s\n(take 4)"]
    full = [r for r in graph["official_default"] if len(r) == 4]
    arms = [("Official default (CUDA Graph on)", full, "#ffd166"),
            ("Official (CUDA Graph off)", graph["official_eager"], OFFICIAL),
            ("RVC-Ultra", graph["ultra"], ULTRA)]
    fig, ax = plt.subplots(figsize=(12, 5.8))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.15)
    title(fig, "Vs official defaults: 4 takes of different lengths in one session",
          "Official captures a new CUDA Graph for every new length and keeps it in VRAM; on 8 GB take 4 spills out of VRAM · log scale")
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
    ax.set_ylabel("seconds (log)")
    ax.set_xticks(range(4), labels, color=TEXT)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=10, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    save(fig, "vs-official-default.png")


def baseline_runs(base):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.12, wspace=0.32)
    title(fig, "Baseline: the whole conversion chain, fresh process per run", "RVC Studio batch mode with only the kernel swapped · official with CUDA Graph off · 4 alternating pairs · bar = median")
    panels = [("short", "5 s clip · per clip", "seconds"), ("long", "60 s clip · per clip", "seconds"), ("convert", "Batch of 6 · total", "seconds")]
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
        ax.set_xticks([0, 1], ["Official RVC", "RVC-Ultra"], color=TEXT)
        ax.set_xlim(-0.6, 1.8)
        ax.set_ylabel(unit)
        ax.set_ylim(0, max(o + u) * 1.2)
    save(fig, "baseline-runs.png")


def stage_breakdown(stages):
    names = list(stages["stages"])
    fig, axes = plt.subplots(1, len(names), figsize=(12, 5.4))
    axes = [axes] if len(names) == 1 else axes
    fig.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.12, wspace=0.35)
    title(fig, "Stages: where the time goes", "Official (CUDA Graph off) / Ultra, 4 alternating processes each, 3 runs per process, median · ms")
    parts = [("content", "Content (HuBERT + index)", "#7a6cff"), ("pitch", "Pitch (RMVPE)", "#38f0ff"),
             ("synthesis", "Synthesis (generator + vocoder)", "#ff4fd8")]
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
        ax.set_title(f"{part['seconds']:.0f} s clip   total ×{ratio:.2f}", color=TEXT, fontsize=13, pad=10)
        ax.set_xticks([0, 1], ["Official RVC", "RVC-Ultra"], color=TEXT)
        ax.set_ylim(0, med["off"]["total"] * 1000 * 1.18)
        ax.set_ylabel("ms")
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(0.98, 0.97), ncol=3,
               fontsize=10, facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    save(fig, "stage-breakdown.png")


def usage(stages, bench):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.14, wspace=0.3)
    title(fig, "Everyday use: time saved", "Left: re-export the same take with a new pitch   Right: M4A batch export (RVC Studio 1.11.3)")
    ax = axes[0]
    names = list(stages["reexport"])
    for i, name in enumerate(names):
        again = stages["reexport"][name]
        off, on = statistics.median(again["off"]) * 1000, statistics.median(again["on"]) * 1000
        ax.bar(i - 0.18, off, 0.34, color=OFFICIAL)
        ax.bar(i + 0.18, on, 0.34, color=ACCENT)
        ax.text(i - 0.18, off, f"{off:.0f}", ha="center", va="bottom", color=MUTED)
        ax.text(i + 0.18, on, f"{on:.0f}\n×{off / on:.2f}", ha="center", va="bottom", color=ACCENT, fontweight="bold")
    ax.set_xticks(range(len(names)), [f"{stages['stages'][n]['seconds']:.0f} s clip" for n in names], color=TEXT)
    ax.set_ylabel("ms")
    ax.set_ylim(0, max(statistics.median(stages["reexport"][n]["off"]) for n in names) * 1000 * 1.35)
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=OFFICIAL), plt.Rectangle((0, 0), 1, 1, color=ACCENT)],
              labels=["Official: recomputes every time", "Ultra: reuses the take's analysis"], loc="upper left", fontsize=9,
              facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    ax = axes[1]
    m4a = bench["m4a_batch_10_short"]
    ax.bar([0, 1], [m4a["before"], m4a["after"]], color=[OFFICIAL, ACCENT], width=0.55)
    for x, v in ((0, m4a["before"]), (1, m4a["after"])):
        ax.text(x, v, f"{v:.2f} s", ha="center", va="bottom", color=TEXT, fontweight="bold")
    ax.set_title(f"10 short clips to M4A   ×{m4a['before'] / m4a['after']:.2f}", color=TEXT, fontsize=13, pad=10)
    ax.set_xticks([0, 1], ["Convert, then encode", "Encode while converting"], color=TEXT)
    ax.set_ylabel("seconds")
    ax.set_ylim(0, m4a["before"] * 1.25)
    ax.grid(axis="x", visible=False)
    save(fig, "usage.png")


def quality(base):
    q = base["quality"]
    rows = [("Official vs official\n(same settings, two runs)", q["off_vs_off"], OFFICIAL),
            ("Ultra vs official", q["ultra_vs_off"], ULTRA),
            ("Ultra vs Ultra\n(same settings, two runs)", q["ultra_vs_ultra"], OFFICIAL)]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.74, bottom=0.2)
    title(fig, "Quality: indistinguishable from official", "Mean log-mel distance in dB (lower = closer) · Ultra vs official equals official vs itself")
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
