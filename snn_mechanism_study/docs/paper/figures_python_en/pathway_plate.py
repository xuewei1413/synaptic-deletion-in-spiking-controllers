"""Pathway interventions: fixed-input spikes and paired closed-loop outcomes."""
import numpy as np
from matplotlib.lines import Line2D
from figure_style import OUT, NAVY, RED, TEAL, arr, plt

fig = plt.figure(figsize=(9.6, 4.1), facecolor="white")
for x, code, title in [(0.025, "A", "Case 1: spikes under fixed input"),
                       (0.545, "B", "Closed-loop outcomes")]:
    fig.text(x, .935, code, fontsize=13, weight="bold")
    fig.text(x + .038, .935, title, fontsize=11)

for i, (role, title) in enumerate([("baseline", "No restoration"),
                                   ("restore", "Restore 13 → 63"),
                                   ("restore_block", "Restore, then block 63 → 126")]):
    ax = fig.add_axes([.121, .71 - .257*i, .345, .127])
    spikes = arr(f"E4_M1_pathway_*/truth/A__{role}__f/*/curves.npz", "dense_spikes")[0]
    for lo, hi, color in [(2.7, 3.3, "#E1F0EE"), (3.7, 4.3, "#F7E5D9")]:
        ax.axvspan(lo, hi, color=color, lw=0)
    for j, y, color in [(63, 1, NAVY), (126, 0, TEAL)]:
        ax.vlines(np.flatnonzero(spikes[:, j])+1, y-.22, y+.22, color=color, lw=1.65)
    ax.set(xlim=(.5, 20.5), ylim=(-.5, 1.5), xticks=[1, 3, 4, 10, 20],
           yticks=[1, 0], yticklabels=["Hidden 63", "Output 126"])
    ax.set_title(title, loc="left", fontsize=9, pad=3)
    ax.tick_params(length=2.5, labelsize=8)
    if i == 2:
        ax.set_xlabel("Internal step", fontsize=9)

ax = fig.add_axes([.625, .25, .345, .60])
for i, (base, restored) in enumerate([(103, 24), (111, 18), (25, 446), (258, 449)]):
    ax.plot([base, restored], [i, i], color="#AFBDBD", lw=.9)
    ax.scatter(base, i, c=NAVY, s=25)
    ax.scatter(restored, i, c=RED if i<2 else TEAL, marker="x" if i<2 else "s", s=36)
    for n, off in [(base, 7), (restored, -13)]:
        ax.annotate(str(n), (n, i), xytext=(0, off), textcoords="offset points",
                    ha="center", fontsize=8)
ax.set(yticks=range(4), yticklabels=[f"Case {n}" for n in range(1, 5)],
       ylim=(3.48, -.48), xlim=(0, 485), xlabel="Decision steps sustained after checkpoint")
ax.tick_params(length=2.5, labelsize=8)
handles = [Line2D([], [], ls="none", marker=m, color=c, markersize=5, label=s)
           for m, c, s in [("o", NAVY, "No restoration"), ("x", RED, "Failed"), ("s", TEAL, "Completed")]]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.23), ncol=3,
          frameon=False, fontsize=8, columnspacing=.85, handlelength=.85, handletextpad=.3)
for ext in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"03_pathway_plate.{ext}", dpi=240, facecolor="white")
