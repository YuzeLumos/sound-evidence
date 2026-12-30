"""Redraw the five empirical figures in Sound Evidence from the released data."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.colors as colors
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch, Rectangle
from matplotlib.textpath import TextToPath

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
# Outer paper sizes (PDF points). The LaTeX column is 3.3125 inches.
W = 238.5
BOX = {2: (230.4, 73.44), 5: (248.4, 65.080544), 7: (240.8, 83.002518)}
INK, MUTED = "#152836", "#364D5E"
FONT = "Arial"


def choose_font(requested: str | None) -> str:
    """Use Arial for the published layout. Also support an explicit local font."""
    candidates = [requested] if requested else ["Arial", "Liberation Sans", "DejaVu Sans"]
    for family in candidates:
        try:
            for weight in ("normal", "bold"):
                findfont(FontProperties(family=family, weight=weight), fallback_to_default=False)
        except ValueError:
            continue
        return family
    raise ValueError("Cannot find the requested font. Try --font 'DejaVu Sans'.")


# Palette studies derived from ggsci (NPG, Lancet, JAMA and Material)
# https://nanx.me/ggsci/articles/ggsci.html
# Each option supplies the FAR color, a comparison color and a third group.
PALETTES = {
    # H1 is the published palette. H2 emphasizes frozen reuse in Figure 2.
    "H1": ("#F0632B", "#216BC0", "#99A8B8"),
    "H2": ("#F0632B", "#216BC0", "#99A8B8"),
}


def mix(a, b, t):
    return "#" + "".join(
        f"{int((1 - t) * int(a[i : i + 2], 16) + t * int(b[i : i + 2], 16) + 0.5):02x}"
        for i in (1, 3, 5)
    )


def lum(hexcolor):
    return sum(
        w * (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
        for w, v in zip((0.2126, 0.7152, 0.0722), colors.to_rgb(hexcolor))
    )


def fg(fill):
    return "#FFFFFF" if lum(fill) < 0.179 else "#000000"


def dark(c):
    for i in range(21):
        col = mix(c, "#0D1620", 0.10 + 0.045 * i)
        if lum(col) <= 0.141:
            return col
    return "#0D1620"


def select(k):
    global KEY, FAR, BLUE, LIGHT, SPECIAL, FAR_TXT
    KEY = k
    FAR, BLUE, acc = PALETTES[k]
    FAR_TXT = dark(FAR)
    LIGHT = mix(BLUE, "#FFFFFF", 0.54)
    SPECIAL = (mix(acc, "#1C2335", 0.27), acc, mix(acc, "#FFFFFF", 0.44))


def export(fig, n, out):
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        out / f"Figure_{n}.pdf",
        bbox_inches=None,
        pad_inches=0,
        facecolor="white",
        metadata={"CreationDate": None, "Title": f"Sound Evidence | Figure {n}"},
    )
    if FULL:
        fig.savefig(
            out / f"Figure_{n}.svg",
            bbox_inches=None,
            pad_inches=0,
            facecolor="white",
            metadata={"Date": None},
        )
        fig.savefig(
            out / f"Figure_{n}.png", dpi=600, bbox_inches=None, pad_inches=0, facecolor="white"
        )
    plt.close(fig)


FULL = False


def focused_group():
    return {"H1": 2, "H2": 1}.get(KEY, 2)


def tint(n, value, group):
    if n == 5:
        fill = (mix(LIGHT, "#FFFFFF", 0.48), mix(BLUE, "#FFFFFF", 0.54), FAR)[group]
    else:
        t = float(colors.Normalize(0.45 if n == 2 else 0.8, 1.0, clip=True)(float(value)))
        other = (n == 2 and group != focused_group()) or (n == 7 and group < 2)
        fill = mix("#FFFFFF", SPECIAL[1] if other else BLUE, 0.085 + 0.68 * t)
    return fill, fg(fill)


tp = TextToPath()


def textwidth(t, size, bold=False):
    prop = FontProperties(family=FONT, weight="bold" if bold else "normal", size=size)
    return tp.get_text_width_height_descent(t, prop, ismath=False)[0]


class Figure:
    def __init__(self, n):
        self.n = n
        pw, ph = BOX[n]
        self.s = pw / W
        self.h = ph / self.s
        # The paper uses Arial. Allow wider substitute glyphs to fit the row
        # labels, headers and signed scores without shrinking the type.
        self.xscale = 1.0
        if FONT.lower() != "arial":
            self.xscale = max(
                1.0,
                textwidth("Transition", 7.18) / 31.9,
                textwidth("Native", 7.72, True) / 23.7,
                textwidth(".000", 7.15, True) / 14.18,
            )
        self.fig = plt.figure(figsize=(pw * self.xscale / 72, ph / 72), facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, W), ylim=(self.h, 0))
        self.ax.axis("off")

    def txt(self, x, y, t, size=7.3, ink=INK, bold=False, align="center", angle=0):
        assert size >= 7.05
        # Align numerals, labels and symbols by cap height.
        self.ax.text(
            x,
            y + (0 if angle else size * 0.348),
            t,
            ha=align,
            va="center" if angle else "baseline",
            color=ink,
            fontweight="bold" if bold else "normal",
            rotation=angle,
            fontsize=size * self.s,
            clip_on=False,
            zorder=5,
        )

    def line(self, x, y, x2, y2, ink, width=0.49):
        self.ax.plot(
            [x, x2], [y, y2], color=ink, lw=width * self.s, solid_capstyle="butt", zorder=3
        )

    def rect(self, x, y, w, h, fill):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, lw=0, edgecolor="none"))

    def save(self, out):
        export(self.fig, self.n, out)


def fmt(x):
    s = f"{x:.3f}"
    if s == "-0.000":
        s = "0.000"
    return s.replace("-0.", "−.").replace("0.", ".")


def readrows(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


# In-column measures shared by every panel.
GUTTER = 2.65
SEP = 0.68
ROWSEP = 2.4
PAD = 0.75
TOP = 21.26
BOTTOM = 0.9


def groups(start, specs):
    """Return the shared text and grid anchors for the two-tier header."""
    gs = []
    cols = []
    x = start
    for name, titles, ws in specs:
        start = x
        for title, w in zip(titles, ws):
            cols.append((x, w, title))
            x += w + SEP
        gs.append((start, x - SEP, name))
        x += GUTTER - SEP
    assert abs(x - GUTTER - (W - PAD)) < 0.01, x
    return gs, cols


def heading(p, gs, cols, stubs):
    for left, end, title in gs:
        focus = ("Native", "Frozen reuse", "Label marker")[focused_group()]
        line = SPECIAL[0] if p.n == 2 and title != focus else BLUE
        fill = mix(line, "#FFFFFF", 0.90)
        fg = dark(mix(line, "#0D1D2B", 0.24))
        p.rect(left, 0.35, end - left, 10.1, fill)
        p.txt((left + end) / 2, 5.42, title, 7.72, fg, True)
        p.line(left, 10.4, end, 10.4, line, 0.55)
    for x, w, s in cols:
        p.txt(x + w / 2, 15.70, s, 7.12, INK)
    for x, name, side in stubs:
        p.txt(x, 15.70, name, 7.14, MUTED, False, side)


def vertical(p, nrows, after=-1):
    h = (p.h - TOP - BOTTOM - (nrows - 1) * SEP - (ROWSEP - SEP if after > 0 else 0)) / nrows
    ys = [TOP + i * (h + SEP) + (ROWSEP - SEP if i >= after > 0 else 0) for i in range(nrows)]
    return ys, h


def cell(p, x, y, w, h, value, group, secondary=None):
    cx = x + w / 2
    cy = y + h / 2
    if value is None:
        p.rect(x, y, w, h, "#F2F3F3")
        p.txt(cx, cy, "–", 7.45, "#516778")
        return
    rgb, ink = tint(p.n, value, group)
    p.rect(x, y, w, h, rgb)
    if p.n == 7:
        mean = fmt(value)
        dev = "<.001" if secondary < 0.0005 else fmt(secondary)
        vs = 7.15
        ss = 7.10
        gap = 1.05 if len(dev) > 4 else (1.53 if w > 39 else 0.96)
        vw = textwidth(mean, vs, True) / p.xscale
        sw = textwidth(dev, ss) / p.xscale
        pm = textwidth("±", ss) / p.xscale
        width = vw + sw + pm + gap * 2
        xx = x + (w - width) * 0.5
        p.txt(xx, cy, mean, vs, ink, True, "left")
        p.txt(xx + vw + gap, cy, "±", ss, ink, False, "left")
        p.txt(xx + vw + pm + 2 * gap, cy, dev, ss, ink, False, "left")
    elif p.n == 5:
        size = 7.5
        right = cx + 1.0 + textwidth(".000", size, True) / p.xscale / 2
        p.txt(right, cy, fmt(value), size, ink, True, "right")
    else:
        p.txt(cx, cy, f"{value:.2f}", 7.35, ink, True)


def diagnostic(out):
    """Hide the SSL native cell and the two in-task diagonals, as in Figure 2."""
    data = json.loads((DATA / "figure_data_paper.json").read_text(encoding="utf-8-sig"))
    p = Figure(2)
    stub = 23.8
    nw = 26.95
    cw = (W - PAD - stub - nw - GUTTER * 2 - 6 * SEP) / 8
    tasks = ("AD", "SA", "PI", "LT")
    g, c = groups(
        stub,
        [
            ("Native", ["Head"], [nw]),
            ("Frozen reuse", tasks, [cw] * 4),
            ("Label marker", tasks, [cw] * 4),
        ],
    )
    heading(p, g, c, [(stub - 2.6, "Model", "right")])
    ys, h = vertical(p, 5, 4)
    for i, row in enumerate(tasks + ("SSL",)):
        y = ys[i]
        p.txt(stub - 2.6, y + h / 2, row, 7.28, INK, False, "right")
        for j, (x, w, _) in enumerate(c):
            block = 0 if j == 0 else (1 if j <= 4 else 2)
            k = 0 if block == 0 else (j - 1) % 4
            v = data[("native", "true_cross_task", "shortcut_linked")[block]][i][k]
            if (block == 0 and i == 4) or (block and k == i):
                v = None
            cell(p, x, y, w, h, v, block)
    p.save(out)


def probes(out):
    rows = readrows("probe300_family_summary.csv")
    values = {
        (t["family"], t["probe"], int(t["budget_percent"])): float(t["CPS_mean"]) for t in rows
    }
    assert len(values) == 12
    p = Figure(5)
    stub = 43.0
    cw = (W - PAD - stub - GUTTER - 2 * SEP) / 4
    g, c = groups(stub, [(k, ["50%", "100%"], [cw] * 2) for k in ("Linear probe", "64-unit MLP")])
    heading(p, g, c, [(stub - 2.6, "Method", "right")])
    ys, h = vertical(p, 3)
    for i, method in enumerate(("Joint CE", "Joint + Pair", "FAR")):
        y = ys[i]
        p.txt(stub - 2.6, y + h / 2, method, 7.28, FAR_TXT if i == 2 else INK, i == 2, "right")
        for j, (x, w, _) in enumerate(c):
            v = values[method, ("linear", "mlp64")[j // 2], (50, 100)[j % 2]]
            cell(p, x, y, w, h, v, i)
    p.save(out)


def conditions(out):
    rows = readrows("domain_shift_plot_data.csv")
    values = {
        (r["dataset"], r["condition"], r["metric"]): (float(r["mean"]), float(r["sample_std"]))
        for r in rows
        if r["plot_panel"] == "recording_conditions"
    }
    assert len(values) == 20
    pairs = [
        ("VCTK", "all"),
        ("DAPS", "clean"),
        ("DAPS", "cleanraw"),
        ("DAPS", "ipad_confroom1"),
        ("DAPS", "iphone_livingroom1"),
    ]
    metrics = ["attribution_macro_f1", "same_formation_auroc", "offset_align", "pair_geo_align"]
    labels = ("SA F1", "SV AUC", "State", "Transition")
    p = Figure(7)
    stub = 35.9
    last = W - PAD - stub - GUTTER - 3 * SEP - 36.45 - 40.4 - 40.4 - 36.45
    g, c = groups(
        stub,
        [
            ("VCTK", ["All"], [36.45]),
            (
                "DAPS",
                ["Clean", "Clean raw", "iPad conf.", "iPhone living"],
                [40.4, 40.4, 36.45, last],
            ),
        ],
    )
    heading(p, g, c, [(stub - 2.6, "Metric", "right")])
    ys, h = vertical(p, 4, 2)
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        y = ys[i]
        p.txt(stub - 2.60, y + h / 2, label, 7.18, INK, False, "right")
        for j, (x, w, _) in enumerate(c):
            mean, sd = values[pairs[j][0], pairs[j][1], metric]
            cell(p, x, y, w, h, mean, i, sd)
    p.save(out)


def frame(ax):
    for name in ("left", "bottom"):
        ax.spines[name].set_color(INK)
        ax.spines[name].set_linewidth(0.62)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D2DBE1", linewidth=0.38, linestyle=(0, (3, 2.2)))
    ax.tick_params(axis="both", length=2.45, width=0.56, pad=1.6, labelsize=7.14, colors=INK)
    # Retain the original break marks and visible y limits on both bar charts.
    d = 0.006 if ax.get_xlim()[0] < -0.6 else 0.011
    for h in (0.0, 0.022):
        ax.plot(
            (-d, d),
            (h - 0.005, h + 0.017),
            transform=ax.transAxes,
            color=INK,
            clip_on=False,
            lw=0.68,
            zorder=8,
        )


def err_kw():
    return dict(ecolor="#151B26", elinewidth=0.58, capsize=1.36, capthick=0.58, zorder=6)


def performance(out):
    # The data use SFV for the task abbreviated SV in the paper.
    rows = readrows("figure4_current_42_cells.csv")
    tasks = ("SA", "PI", "SFV", "LT", "Path", "Open")
    names = ("SA", "PI", "SV", "LT", "Path", "Open")
    data = ("MLAAD", "CodecFake+", "MLAAD-SV", "PartialSpoof", "CPSFactorial-v2", "MLAAD Open-Set")
    series = (
        "far_full",
        "far_loto",
        "wavlm",
        "xlsr",
        "specialist_1",
        "specialist_2",
        "specialist_3",
    )
    cells = {(r["task"], r["slot"]): r for r in rows}
    assert len(cells) == len(rows) == 42
    assert all((int(r["seed_count"]) > 1) == bool(r["sample_SD_percent"]) for r in rows)
    values = np.array(
        [[float(cells[task, s]["mean_AUROC_percent"]) for task in tasks] for s in series]
    )
    sds = np.array(
        [[float(cells[task, s]["sample_SD_percent"] or "nan") for task in tasks] for s in series]
    )
    highest = values + np.nan_to_num(sds)
    assert (values - np.nan_to_num(sds)).min() > 35 and highest.max() < 112
    x = np.arange(6)
    offsets = np.array([-0.38, -0.28, -0.08, 0.02, 0.12, 0.22, 0.32])
    faces = [FAR, mix(FAR, "#FFFFFF", 0.76), BLUE, LIGHT, *SPECIAL]
    labels = [
        "FAR-Full (target-trained)",
        "FAR-LOTO (target-excluded)",
        "WavLM",
        "XLS-R",
        "Specialists",
    ]
    # The 515.52-bp source is placed at width 504 bp in the paper.
    k = 515.52 / 504

    def pt(x):
        return x * k

    fig = plt.figure(figsize=(515.52 / 72, 94.2698822 / 72), dpi=150, facecolor="white")
    ax = fig.add_axes((0.057, 0.191, 0.938, 0.672))
    ax.set_xlim(-0.64, 5.525)
    ax.set_ylim(35, 112)
    frame(ax)
    ax.set_ylabel("Macro-AUROC (%)", fontsize=pt(7.15), labelpad=1.55, color=INK)
    ax.set_yticks(range(40, 101, 10))
    ax.tick_params(axis="y", labelsize=pt(7.12))
    ax.set_xticks([])
    patches = []
    for j, face in enumerate(faces):
        style = dict(
            facecolor=face,
            edgecolor=(FAR_TXT if j < 2 else mix(face, "#18202B", 0.69)),
            hatch="//" if j == 1 else None,
            linewidth=0.56 if j < 2 else 0.34,
        )
        patches.append(Patch(**style))
        xs = x + offsets[j]
        ax.bar(xs, values[j] - 35, width=0.082, bottom=35, **style, zorder=3)
        has_error = np.isfinite(sds[j])
        if has_error.any():
            ax.errorbar(
                xs[has_error], values[j][has_error], yerr=sds[j, has_error], fmt="none", **err_kw()
            )
    rate = 77 / (94.2698822 * 0.672)
    for i in range(len(tasks)):
        # Compare FAR-Full against the best non-FAR system on this task.
        other = 2 + int(values[2:, i].argmax())
        delta = values[0, i] - values[other, i]
        color = FAR_TXT if delta >= 0 else "#3E4953"
        a, b = i + offsets[0], i + offsets[other]
        bot1, bot2 = highest[0, i] + 0.84 * rate, highest[other, i] + 0.84 * rate
        cap = max(bot1, bot2) + 2.5 * rate
        ax.plot([a, a, b, b], [bot1, cap, cap, bot2], color=color, lw=0.55, zorder=7)
        ax.annotate(
            f"{delta:+.1f}".replace("-", "−"),
            ((a + b) * 0.5, cap),
            ha="center",
            va="center",
            fontsize=pt(7.10),
            color=color,
            weight="bold",
            bbox=dict(boxstyle="square,pad=.065", facecolor="white", edgecolor="none"),
            zorder=8,
        )
        ax.annotate(
            f"{values[0, i]:.1f}",
            (a - 0.041, values[0, i]),
            xytext=(-1.05, -0.45),
            textcoords="offset points",
            ha="right",
            va="top",
            color=FAR_TXT,
            weight="bold",
            fontsize=pt(7.12),
            zorder=7,
        )
        for lbl, dy, wt, fsize in [
            (names[i], -1.65, "bold", 7.34),
            (data[i], -10.18, "normal", 7.10),
        ]:
            ax.annotate(
                lbl,
                (i, 0),
                xycoords=ax.get_xaxis_transform(),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                va="top",
                annotation_clip=False,
                clip_on=False,
                weight=wt,
                fontsize=pt(fsize),
                color=INK,
            )
    fig.legend(
        [*patches[:4], tuple(patches[4:])],
        labels,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.004),
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.09)},
        frameon=False,
        handlelength=1.53,
        handleheight=0.77,
        handletextpad=0.42,
        columnspacing=1.70,
        borderaxespad=0,
        fontsize=pt(7.20),
        labelcolor=INK,
    )
    export(fig, 4, out)


def capacity(out):
    rows = readrows("figure6_plot_data.csv")
    cells = {(r["method"], r["scale"]): r for r in rows}
    assert len(cells) == len(rows) == 18
    for row in rows:
        v = [float(row["seed_" + str(i)]) for i in (1, 2, 3)]
        assert abs(statistics.mean(v) - float(row["mean"])) < 1e-12
        assert abs(statistics.stdev(v) - float(row["sample_sd"])) < 1e-12
    scales = ("0p5x", "1x", "2x", "4x", "8x", "16x")
    methods = ("Joint CE", "Joint + Pair", "FAR")
    x = np.arange(6)
    fig = plt.figure(figsize=(238.5 / 72, 95.04 / 72), dpi=180, facecolor="white")
    ax = fig.add_axes((0.10, 0.222, 0.893, 0.645))
    ax.set_xlim(-0.55, 5.55)
    ax.set_ylim(0.64, 0.92)
    frame(ax)
    ax.set_xticks(x, ("0.5×", "1×", "2×", "4×", "8×", "16×"))
    ticks = (0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
    ax.set_yticks(ticks, [f"{t:.2f}" for t in ticks])
    ax.set_xlabel("Capacity (1× = 2.91M params)", fontsize=7.2, labelpad=2.16, color=INK)
    patches = []
    for m, (method, face) in enumerate(zip(methods, (LIGHT, BLUE, FAR))):
        ys = np.array([float(cells[method, s]["mean"]) for s in scales])
        sds = np.array([float(cells[method, s]["sample_sd"]) for s in scales])
        assert np.all(ys - sds > 0.64) and np.all(ys + sds < 0.92)
        xx = x + (m - 1) * 0.235
        style = dict(facecolor=face, edgecolor=mix(face, "#101720", 0.66), linewidth=0.48)
        patches.append(Patch(**style, label=method))
        ax.bar(xx, ys, width=0.235 * 0.9, bottom=0, **style, yerr=sds, error_kw=err_kw(), zorder=3)
        if m == 2:
            for xx_, v in zip(xx, ys):
                ax.annotate(
                    f"{v:.3f}".lstrip("0"),
                    (xx_, v),
                    xytext=(-2.10, 1.20),
                    textcoords="offset points",
                    ha="right",
                    va="bottom",
                    fontsize=7.14,
                    fontweight="bold",
                    color=FAR_TXT,
                    zorder=7,
                )
    title = fig.text(
        0.10, 0.945, "Path-change F1 ↑", ha="left", va="center", fontsize=7.14, color=INK
    )
    lg = fig.legend(
        handles=patches,
        loc="upper right",
        bbox_to_anchor=(1.002, 1.01),
        ncol=3,
        frameon=False,
        fontsize=7.12,
        handlelength=1.15,
        handletextpad=0.33,
        columnspacing=0.92,
        borderaxespad=0,
        labelcolor=INK,
    )
    fig.canvas.draw()
    assert not title.get_window_extent().overlaps(lg.get_window_extent())
    export(fig, 6, out)


def render(output: Path, theme: str = "H1", font: str | None = None, all_formats: bool = False):
    """Generate the five plots without training models or accessing the network."""
    global FONT, FULL
    FONT = font or choose_font(None)
    FULL = all_formats
    select(theme)
    print(f"Drawing Figures 2, 4, 5, 6 and 7 with {FONT} in {output}")
    with mpl.rc_context(
        {
            "hatch.linewidth": 0.82,
            "svg.hashsalt": "SoundEvidence",
            "font.family": FONT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "pdf.use14corefonts": False,
            "axes.unicode_minus": True,
        }
    ):
        for fn in (diagnostic, performance, probes, capacity, conditions):
            fn(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--palette",
        choices=list(PALETTES),
        default="H1",
        help="Use H1 for the paper or H2 to highlight frozen reuse in Figure 2.",
    )
    parser.add_argument(
        "--font",
        help="Installed font family. Defaults to Arial, then Liberation Sans or DejaVu Sans.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "generated",
        help="Destination directory (default: figures/generated).",
    )
    parser.add_argument(
        "--all-formats", action="store_true", help="Also export SVG and 600 dpi PNG files."
    )
    parser.add_argument(
        "--colors",
        nargs=3,
        metavar=("FAR", "BASE", "GROUP"),
        help="Override the palette with three six-digit RGB values.",
    )
    args = parser.parse_args()
    if args.colors:
        vals = [s.strip().removeprefix("#") for s in args.colors]
        if not all(len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s) for s in vals):
            parser.error("--colors requires three six-digit RGB values")
        args.palette = "custom"
        PALETTES["custom"] = tuple("#" + s for s in vals)
    try:
        family = choose_font(args.font)
    except ValueError as error:
        parser.error(str(error))
    render(args.out, args.palette, family, args.all_formats)


if __name__ == "__main__":
    main()
