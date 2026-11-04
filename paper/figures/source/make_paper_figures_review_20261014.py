from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.font_manager import fontManager


ROOT = Path(__file__).resolve().parent
FONT_DIR = Path("/System/Library/Fonts/Supplemental")
for name in (
    "Times New Roman.ttf",
    "Times New Roman Bold.ttf",
    "Times New Roman Italic.ttf",
    "Times New Roman Bold Italic.ttf",
):
    fontManager.addfont(FONT_DIR / name)

mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    }
)

INK = "#211A3E"
PURPLE = "#453370"
LAVENDER = "#A597B6"
CREAM = "#FEF3E8"
PINK = "#D06C9D"
GRAY = "#6D6778"
LIGHT_GRAY = "#F5F2F6"
GRID = "#DED7E4"
BLUE = PURPLE
BLUE_LIGHT = "#EEE9F4"
ORANGE = PINK
ORANGE_LIGHT = "#F8E6EF"
TEAL = "#675887"
TEAL_LIGHT = "#F0EDF5"
PURPLE_LIGHT = "#E8E2EE"


def box(ax, xy, wh, title, subtitle="", fc="white", ec=INK, lw=1.0, title_color=INK):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.61, title, ha="center", va="center", weight="bold", color=title_color)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.29, subtitle, ha="center", va="center", color=GRAY, fontsize=8.5)
    return patch


def arrow(ax, start, end, color=GRAY, lw=1.15, style="-|>", rad=0.0, dashed=False):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=10,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        linestyle="--" if dashed else "-",
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(patch)
    return patch


def motivation():
    fig, ax = plt.subplots(figsize=(4.0, 1.82))
    ax.set_xlim(0, 4.0)
    ax.set_ylim(0, 1.82)
    ax.axis("off")

    def small_box(x, y, w, h, title, subtitle, fc, ec):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            linewidth=1.0, edgecolor=ec, facecolor=fc,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=8.3, weight="bold", color=ec)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=7.0, color=GRAY)

    ax.text(0.08, 1.69, "A real shortcut failure of the supervised model", fontsize=9.8,
            color=INK, weight="bold", ha="left", va="center")
    small_box(0.08, 1.00, 1.18, 0.50, "Observed history",
              "running-shoe models\nXiaomi Band · Watch", BLUE_LIGHT, BLUE)
    small_box(1.62, 0.98, 2.27, 0.54, "Generated prospective interests",
              "sports nutrition · SPORTS WATCH\nrecovery gear", PURPLE_LIGHT, PURPLE)
    arrow(ax, (1.26, 1.25), (1.62, 1.25), PURPLE)

    small_box(0.08, 0.20, 1.18, 0.50, "Target deletion",
              "remove direct smart-\nwatch search", ORANGE_LIGHT, ORANGE)
    small_box(1.62, 0.18, 2.27, 0.54, "Generated prospective interests",
              "sports nutrition · SPORTS WATCH\nsports apparel", PURPLE_LIGHT, PURPLE)
    arrow(ax, (1.26, 0.45), (1.62, 0.45), PURPLE)
    ax.text(2.75, 0.82, r"target persists;  target $\Delta$CE = 0.017",
            ha="center", va="center", fontsize=7.2, color=PINK, weight="bold")

    fig.savefig(ROOT / "motivation_shortcut_case_review.pdf")
    fig.savefig(ROOT / "motivation_shortcut_case_review.png", dpi=240)
    plt.close(fig)


def framework():
    fig, ax = plt.subplots(figsize=(13.8, 3.55))
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 3.65)
    ax.axis("off")

    ax.text(0.18, 3.40, "Behavior-contrastive on-policy distillation", weight="bold", color=INK, fontsize=11.5)

    box(ax, (0.18, 1.54), (1.58, 0.86), "User history", r"$H_u$: queries and actions", LIGHT_GRAY, GRAY)
    box(ax, (2.10, 1.54), (1.78, 0.86), "Student policy", r"$G$ unordered set rollouts", BLUE_LIGHT, BLUE, title_color=BLUE)
    box(ax, (4.22, 2.12), (1.75, 0.72), "General teacher value", r"$V_\phi(S,H_u)$", PURPLE_LIGHT, PURPLE, title_color=PURPLE)

    box(ax, (4.22, 1.10), (1.75, 0.68), "Target removal", r"remove evidence for $z$", ORANGE_LIGHT, ORANGE, title_color=ORANGE)
    box(ax, (4.22, 0.38), (1.75, 0.68), "Matched control", "same count, type, and time", BLUE_LIGHT, BLUE, title_color=BLUE)

    box(ax, (6.34, 0.58), (1.88, 1.03), "Behavior contrast", r"$B_\phi(z)=v_\phi^c-v_\phi^-$", TEAL_LIGHT, TEAL, title_color=TEAL)
    box(ax, (6.34, 2.12), (1.88, 0.72), "Set value", "plausible, prospective, grounded", PURPLE_LIGHT, PURPLE, title_color=PURPLE)
    box(ax, (8.60, 1.48), (1.75, 0.92), "Calibrated reward", r"$R=V+\lambda[B]_+$", "#F3EFF8", PURPLE, title_color=PURPLE)
    box(ax, (10.82, 1.48), (1.80, 0.92), "On-policy update", "optimize student rollouts", BLUE_LIGHT, BLUE, title_color=BLUE)

    arrow(ax, (1.76, 1.97), (2.10, 1.97), BLUE)
    arrow(ax, (3.88, 2.05), (4.22, 2.46), PURPLE)
    arrow(ax, (3.88, 1.85), (4.22, 1.44), ORANGE)
    arrow(ax, (3.88, 1.69), (4.22, 0.72), BLUE)
    arrow(ax, (5.97, 1.44), (6.34, 1.20), ORANGE)
    arrow(ax, (5.97, 0.72), (6.34, 0.90), BLUE)
    arrow(ax, (8.22, 2.46), (8.60, 2.05), PURPLE)
    arrow(ax, (8.22, 1.11), (8.60, 1.75), TEAL)
    arrow(ax, (10.35, 1.94), (10.82, 1.94), BLUE)
    ax.plot([11.72, 11.72, 3.00], [1.48, 0.10, 0.10], color=BLUE, lw=1.15, ls="--")
    arrow(ax, (3.00, 0.10), (3.00, 1.54), BLUE, dashed=True)
    ax.text(7.20, 0.16, "student-generated rollouts form the next on-policy batch", color=BLUE, fontsize=8.4, ha="center")

    fig.savefig(ROOT / "bcopd_framework_core_review.pdf")
    fig.savefig(ROOT / "bcopd_framework_core_review.png", dpi=220)
    plt.close(fig)


def case_study():
    fig, ax = plt.subplots(figsize=(3.35, 2.28))
    ax.set_xlim(0, 3.35)
    ax.set_ylim(0, 2.28)
    ax.axis("off")

    ax.text(0.08, 2.12, "Candidate: camera accessories", color=INK, weight="bold", fontsize=9.6)
    box(ax, (0.08, 1.22), (1.43, 0.70), "Target removal",
        "DJI Pocket · Action\nInsta360 · tripod", ORANGE_LIGHT, ORANGE, title_color=ORANGE)
    box(ax, (1.84, 1.22), (1.43, 0.70), "Matched control",
        "phones · clothing\npersonal care", BLUE_LIGHT, BLUE, title_color=BLUE)
    ax.text(0.795, 1.05, "candidate-related evidence", ha="center", va="center", fontsize=7.2, color=GRAY)
    ax.text(2.555, 1.05, "same count, source, and recency", ha="center", va="center", fontsize=7.2, color=GRAY)

    ax.plot([0.18, 3.17], [0.82, 0.82], color=GRID, lw=1.0)
    ax.text(0.10, 0.58, "Set-OPD", color=INK, fontsize=8.3, weight="bold")
    ax.text(0.10, 0.25, "BC-OPD", color=INK, fontsize=8.3, weight="bold")
    x0, scale = 1.00, 5.55
    for y, target, control, lift, color in [
        (0.59, 0.200, 0.014, 0.185, LAVENDER),
        (0.26, 0.296, -0.005, 0.301, PINK),
    ]:
        ax.plot([x0, x0 + target * scale], [y, y], color=color, lw=7, solid_capstyle="round")
        ax.plot([x0, x0 + max(control, 0) * scale], [y - 0.11, y - 0.11], color=PURPLE, lw=3, solid_capstyle="round")
        ax.text(2.76, y - 0.01, f"Lift {lift:.3f}", fontsize=8.0, color=color, weight="bold", ha="left")
    ax.text(1.00, 0.02, "target response", fontsize=6.8, color=GRAY, ha="left")
    ax.text(1.83, 0.02, "control drift", fontsize=6.8, color=GRAY, ha="left")

    fig.savefig(ROOT / "camera_case_review.pdf")
    fig.savefig(ROOT / "camera_case_review.png", dpi=240)
    plt.close(fig)


def deployment():
    fig, ax = plt.subplots(figsize=(3.35, 1.38))
    ax.set_xlim(0, 3.35)
    ax.set_ylim(0, 1.38)
    ax.axis("off")

    items = [
        (0.03, "Interest\nset", r"$\{z_1,\ldots,z_K\}$", BLUE_LIGHT, BLUE),
        (0.70, "Interest\nvectors", "user tower", TEAL_LIGHT, TEAL),
        (1.37, "Parallel\nrecall", "ANN / interest", ORANGE_LIGHT, ORANGE),
        (2.04, "Quota\nmerge", "deduplicate", PURPLE_LIGHT, PURPLE),
        (2.71, "Production\nranking", "ranker stack", LIGHT_GRAY, GRAY),
    ]
    for x, title, subtitle, fc, ec in items:
        patch = FancyBboxPatch(
            (x, 0.42), 0.56, 0.62,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            linewidth=1.0, edgecolor=ec, facecolor=fc,
        )
        ax.add_patch(patch)
        ax.text(x + 0.28, 0.82, title, ha="center", va="center", fontsize=6.1, weight="bold", color=ec, linespacing=0.9)
        ax.text(x + 0.28, 0.56, subtitle, ha="center", va="center", fontsize=5.4, color=GRAY)
    for x in [0.59, 1.26, 1.93, 2.60]:
        arrow(ax, (x, 0.73), (x + 0.11, 0.73), PURPLE, lw=1.0)
    ax.text(1.675, 1.25, "Teacher-free online serving", ha="center", va="center", fontsize=9.5, weight="bold", color=INK)
    ax.text(1.675, 0.15, "Each generated interest acts as an independent recall channel.", ha="center", va="center", fontsize=7.4, color=GRAY)

    fig.savefig(ROOT / "deployment_pipeline_review.pdf")
    fig.savefig(ROOT / "deployment_pipeline_review.png", dpi=240)
    plt.close(fig)


def evidence_selectivity():
    methods = ["Set-OPD", "Target-only", "Additive", "BC-OPD"]
    target = [0.0851, 0.0960, 0.0872, 0.0938]
    control = [0.0609, 0.0695, 0.0619, 0.0604]
    lift = [0.0882, 0.0902, 0.0906, 0.0960]

    navy = "#211A3E"
    purple = "#453370"
    lavender = "#A597B6"
    cream = "#FEF3E8"
    pink = "#D06C9D"

    fig, ax = plt.subplots(figsize=(3.35, 2.42))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    x = list(range(len(methods)))
    width = 0.30
    ax.bar([v - width / 2 for v in x], target, width, color=purple, label="Target response")
    ax.bar([v + width / 2 for v in x], control, width, color=lavender, label="Control drift")

    ax.set_ylabel("Response change", fontsize=9)
    ax.set_xticks(x, methods)
    ax.set_ylim(0.0, 0.112)
    ax.tick_params(axis="both", labelsize=8.2)
    ax.grid(axis="y", color=cream, linewidth=1.0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(navy)

    ax2 = ax.twinx()
    ax2.plot(x, lift, color=pink, marker="o", markersize=4.5, linewidth=1.8, label="Evidence lift")
    ax2.set_ylim(0.082, 0.100)
    ax2.set_ylabel("Evidence lift", color=pink, fontsize=9)
    ax2.tick_params(axis="y", colors=pink, labelsize=8.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(pink)

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(
        handles1 + handles2,
        labels1 + labels2,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        fontsize=7.0,
        columnspacing=0.55,
        handlelength=1.15,
        handletextpad=0.3,
    )
    fig.subplots_adjust(left=0.17, right=0.82, bottom=0.18, top=0.80)
    fig.savefig(ROOT / "evidence_selectivity.pdf")
    fig.savefig(ROOT / "evidence_selectivity.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    motivation()
    framework()
    evidence_selectivity()
    case_study()
    deployment()
