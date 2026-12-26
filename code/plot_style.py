"""
The look all plots share.

The idea is a ledger, where losses are written in red. AdaHedge is the only red
line. A colour means the same thing in every plot, and any two of them stay
apart for colour-blind readers too.
"""

import matplotlib

# Draw to files only, without opening a window.
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

GROUND    = "#FFFFFF"  # the report's paper, so a plot has no visible box there
INK       = "#251D1F"  # titles, names, and the plain choice: a rate of 1, buy-and-hold
SOFT_INK  = "#4B4245"  # axes, subtitles, limits
RULE      = "#EBE6E7"  # grid
RED       = "#C4122F"  # AdaHedge, dashed for the 2014 version

VIOLET    = "#9F75E1"  # knows the future: the post-hoc rate, the best expert
BLUE      = "#1C50A7"  # the rate with the best guarantee, η*(T)
TEAL      = "#11A68B"  # the lowest rate picked by hand
OCHRE     = "#C17F21"  # a rate of 0.5
PLUM      = "#673267"  # the simple rate that falls with time, √(8 ln K / t)
GREY      = "#6B6266"  # doesn't learn, or many lines at once

# AdaHedge under different costs: the higher, the darker.
RED_STEPS = ["#EE8E9B", "#DC5468", RED, "#5E0716"]

# How much of the money is somewhere: from nothing to all of it.
RED_SCALE = LinearSegmentedColormap.from_list(
    # Small shares get a visible tint: most experts hold less than 10%.
    "ledger", [(0, GROUND), (0.1, "#F7CDD3"), (0.35, "#E67E8D"), (0.65, RED), (1, "#5E0716")]
)

# Inches. The report prints both at exactly this size, so 9 pt stays 9 pt.
FULL_WIDTH = 6.3
HALF_WIDTH = 3.05

plt.rcParams.update({
    "figure.facecolor":      GROUND,
    "savefig.facecolor":     GROUND,
    "savefig.dpi":           250,
    "figure.constrained_layout.use":   True,
    "figure.constrained_layout.h_pad": 0.04,
    "figure.constrained_layout.w_pad": 0.04,
    # A serif fits a ledger and the report. This one comes with Matplotlib.
    "font.family":           "STIXGeneral",
    "font.size":             9,
    "text.color":            INK,
    "mathtext.fontset":      "stix",
    "axes.facecolor":        GROUND,
    "axes.edgecolor":        "#C9C0C2",
    "axes.linewidth":        0.7,
    "axes.labelcolor":       SOFT_INK,
    "axes.labelsize":        9,
    "axes.titlesize":        11,
    "axes.titleweight":      "bold",
    "axes.titlecolor":       INK,
    "axes.titlelocation":    "left",
    "axes.spines.top":       False,
    "axes.spines.right":     False,
    "axes.spines.left":      False,
    "axes.grid":             True,
    "axes.grid.axis":        "y",
    "axes.axisbelow":        True,
    "grid.color":            RULE,
    "grid.linewidth":        0.7,
    "xtick.color":           "#C9C0C2",
    "xtick.labelcolor":      SOFT_INK,
    "xtick.labelsize":       8.5,
    "xtick.major.size":      3,
    "ytick.labelcolor":      SOFT_INK,
    "ytick.labelsize":       8.5,
    "ytick.major.size":      0,
    "lines.solid_capstyle":  "round",
    "lines.solid_joinstyle": "round",
    "legend.facecolor":      GROUND,
    "legend.edgecolor":      "none",
    "legend.framealpha":     1.0,
    "legend.fontsize":       9,
    "legend.handlelength":   1.6,
    "legend.borderaxespad":  0.2,
})


def set_title(ax, title: str, subtitle: str = "") -> None:
    """The title says what the plot shows, the subtitle what's drawn."""
    ax.set_title(title, pad=21 if subtitle else 7)
    if subtitle:
        text = ax.annotate(
            subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 8),
            textcoords="offset points", color=SOFT_INK, annotation_clip=False,
        )
        text.set_in_layout(False)  # a long subtitle must not squeeze the plot


def set_figure_title(fig, title: str, subtitle: str) -> None:
    """The same for a figure with several panels, above all of them."""
    height = fig.get_size_inches()[1]
    fig.text(0.01, 1 - 0.07 / height, title, va="top", fontsize=11, fontweight="bold")
    fig.text(0.01, 1 - 0.29 / height, subtitle, va="top", color=SOFT_INK)
    layout = fig.get_layout_engine()
    if layout is not None:
        layout.set(rect=(0, 0, 1, 1 - 0.52 / height))


def set_panel_title(ax, title: str) -> None:
    ax.set_title(title, fontsize=9, fontweight="normal", pad=4)


def set_dates(ax, years_between_ticks: int = 1) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator(years_between_ticks))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _spread(positions: list[float], smallest_gap: float) -> list[float]:
    """Move sorted positions apart until none are closer than the gap."""
    groups = [[p, 1] for p in positions]  # centre, number of labels
    i = 0
    while i < len(groups) - 1:
        (low, n_low), (high, n_high) = groups[i], groups[i + 1]
        if high - low < smallest_gap * (n_low + n_high) / 2:
            groups[i:i + 2] = [[(low * n_low + high * n_high) / (n_low + n_high), n_low + n_high]]
            i = max(i - 1, 0)
        else:
            i += 1
    return [
        centre + (k - (n - 1) / 2) * smallest_gap
        for centre, n in groups for k in range(n)
    ]


def label_line_ends(ax, x_end, lines: list[tuple], gap: float = 11.0) -> None:
    """
    Write each line's name next to its end. Where ends are too close, the names
    move apart and a thin line in the line's colour leads back to its end.

    Args:
        lines : (y at the end, name, colour, bold) for each line.
        gap   : smallest distance between two names, in points.
    """
    ax.figure.canvas.draw()  # the size of the axes is only known after this
    points_per_pixel = 72.0 / ax.figure.dpi
    lines = sorted(lines, key=lambda line: line[0])
    heights = [ax.transData.transform((0, y))[1] * points_per_pixel for y, *_ in lines]
    for (y, name, colour, bold), height, new_height in zip(lines, heights, _spread(heights, gap)):
        ax.annotate(
            name, xy=(x_end, y), xytext=(16, new_height - height),
            textcoords="offset points", va="center", ha="left", linespacing=0.95,
            fontweight="bold" if bold else "normal", annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=colour, linewidth=1.0,
                            shrinkA=2, shrinkB=1, relpos=(0, 0.5)),
        )


def label_on_lines(ax, x, lines: list[tuple], gap: float = 11.0) -> None:
    """
    Write each line's name just above it, at one x. For lines that meet at the end.
    Lines too close to each other share one label.

    Args:
        lines : (y at x, name) for each line.
        gap   : smallest distance between two lines with their own label, in points.
    """
    ax.figure.canvas.draw()
    points_per_pixel = 72.0 / ax.figure.dpi
    groups = []  # [height in points, y, names]
    for y, name in sorted(lines):
        height = ax.transData.transform((0, y))[1] * points_per_pixel
        if groups and height - groups[-1][0] < gap:
            groups[-1] = [height, y, [*groups[-1][2], name]]
        else:
            groups.append([height, y, [name]])
    for _, y, names in groups:
        ax.annotate(", ".join(names), xy=(x, y), xytext=(0, 2.5),
                    textcoords="offset points", va="bottom", ha="center")


def save(fig, path: str) -> None:
    fig.savefig(path)
    plt.close(fig)
    print(f"  [SAVED] {path}")
