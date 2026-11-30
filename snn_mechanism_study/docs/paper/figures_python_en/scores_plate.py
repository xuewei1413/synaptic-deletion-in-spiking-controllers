"""Independent scores for the eight frozen controllers."""
import numpy as np
from figure_style import OUT, GREY, TEAL, data, plt

def load(tag):
    return (data(f"*{tag}*/A_scores_sealed/*/record.json")["scores"],
            data(f"*{tag}*/B_truth_scores.json"))

r, s = load("RC1")
g, h = load("GF2")
ids = np.asarray(h["network_seeds"])
assert np.array_equal(ids, np.arange(261300100, 261300108))
for record in (r, s, g):
    assert np.array_equal(record["network_seeds"], ids)
R, S, G, H = [100*np.asarray(obj[k])[:, -1] for obj, k in
              [(r,"rho"), (s,"rho"), (g,"probabilities"), (h,"probabilities")]]
J = 100*np.asarray(h["probabilities"])[:, 1:].mean(axis=1)
i, j, k = [np.flatnonzero(ids == n).item() for n in (261300101, 261300103, 261300105)]
assert (G[i], H[i]) == (G[j], H[j]) == (61/64*100, 62/64*100)
assert (G[k], H[k]) == (56/64*100, 58/64*100)
fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.55))
fig.subplots_adjust(left=.071, right=.99, bottom=.215, top=.845, wspace=.42)
accent = "#B44716"
for idx, (a, x, y, title) in enumerate(zip(
        axes, (R,G,S), (S,H,J), ("Retention after 20% deletion","Completion under joint shift","Scores for the same network"))):
    a.set_aspect("equal")
    a.set(xlim=(-4,104), ylim=(-4,104), xticks=[0,50,100], yticks=[0,50,100],
          xlabel="Sample A prediction (%)" if idx<2 else "Retention after 20% deletion (%)",
          ylabel="Sample B simulation (%)" if idx<2 else "Mean completion across shifts (%)")
    a.tick_params(length=3,labelsize=8)
    a.text(-.10, 1.10, "ABC"[idx], transform=a.transAxes, fontsize=13, weight="bold")
    a.text(.04, 1.10, title, transform=a.transAxes, fontsize=10)
    mask = np.ones(len(ids), dtype=bool)
    if idx == 2:
        mask[[i,j]] = False
    a.scatter(x[mask],y[mask],s=29,edgecolor=TEAL,facecolor="none",lw=1.1,zorder=3)
    if idx < 2:
        a.plot([0,100],[0,100],c=GREY,ls="--",lw=.75,zorder=1)
        a.text(99, 8, f"Mean absolute difference\nbetween samples\n{np.abs(x-y).mean():.2f} percentage points",
               ha="right",va="bottom",color=GREY,fontsize=8)
    if idx == 1:
        a.annotate("101 / 103", (x[i],y[i]), xytext=(58,99), ha="right",va="center",
                   fontsize=8, arrowprops=dict(arrowstyle="-",color=GREY,lw=.7,shrinkB=3))
    if idx == 2:
        a.scatter(x[[i,j]],y[[i,j]],s=32,c=accent,zorder=4)
        for row in (i,j):
            a.annotate(str(ids[row]%1000), (x[row],y[row]), xytext=(5,-9),
                       textcoords="offset points", color=accent, fontsize=9)
for ext in ("png","pdf","svg"):
    fig.savefig(OUT / f"05_scores_plate.{ext}", dpi=240, facecolor="white")
