"""Paired CartPole trajectories and the separate weak-heterogeneity error case."""
import numpy as np
from matplotlib.lines import Line2D
from figure_style import OUT, NAVY, TEAL, RED, GREY, arr, plt

fig = plt.figure(figsize=(11.2, 4.6), facecolor="white")
for x, letter, title in [(.018, "A", "Trajectories from the same checkpoint"),
                         (.624, "B", "Action error under weak heterogeneity")]:
    fig.text(x, .94, letter, fontsize=13, weight="bold")
    fig.text(x+.034, .94, title, fontsize=11)
steps = np.arange(403, 443)
for i, (op, ref) in enumerate([("z", "baselines/c09"),
                               ("w11_h033_p06_k02", "forecasts/c09__w11_h033_p06_k02")]):
    q = arr(f"E5C_M1_prospective_*/{ref}/*/curves.npz", "environment_state_after")
    z = arr(f"E5C_M1_truth_*/truth/c09__{op}/*/curves.npz", "environment_state_after")
    assert len(q) == len(z) == 442
    for j, (k, scale, title) in enumerate([(0, 1, "Cart position (m)"), (2, 180/np.pi, "Pole angle (°)")]):
        a = fig.add_axes([.065+j*.285, .58-i*.37, .22, .23])
        axlim = (-2.6, -1.8) if not j else (-14.6, 14.6)
        trace, observed = q[-40:, k]*scale, z[-40:, k]*scale
        assert min(trace.min(), observed.min()) >= axlim[0] and max(trace.max(), observed.max()) <= axlim[1]
        for limit in ((-2.4,) if not j else (-12, 12)):
            a.axhline(limit, c=RED, ls="--", lw=.75)
        a.plot(steps, trace, c=TEAL, lw=1.25)
        ix = np.r_[np.arange(0, 39, 4), 39]
        a.plot(steps[ix], observed[ix], "o", mfc="white", mec=NAVY, mew=.7, ms=3)
        a.set(xlim=(402,443.8), ylim=axlim, xticks=[403,422,442],
              yticks=[-2.6,-2.4,-2.2,-2,-1.8] if not j else [-12,0,12])
        a.tick_params(labelsize=8, length=2.5)
        a.set_title(("No intervention" if not i else "Intervention")+" · "+title, loc="left", fontsize=9, pad=4)
        if not j:
            a.text(.025,.06,f"Final: {observed[-1]:.4f} m", transform=a.transAxes,
                   color=RED if not i else NAVY, fontsize=8)
fig.text(.319,.115,"Decision step after checkpoint",ha="center",fontsize=9)
handles = [Line2D([],[],c=TEAL,label="Prediction"), Line2D([],[],ls="",marker="o",ms=4,
           mfc="white",mec=NAVY,label="Full-state simulation"), Line2D([],[],c=RED,ls="--",lw=.8,label="Task limit")]
fig.legend(handles=handles, loc="lower center",bbox_to_anchor=(.319,.013),frameon=False,ncol=3,fontsize=8)

a = fig.add_axes([.657,.615,.311,.2], xlim=(.3985,.40175),ylim=(0,1))
a.axis("off")
a.set_title("Prethreshold membrane potential",loc="left",fontsize=9,pad=3)
a.hlines(.4,.3986,.4016,color=GREY,lw=.75)
a.vlines(.4,.23,.62,color=RED,ls="--",lw=1)
for x, label, number, col in [(.399006,"Simulated","0.399006",NAVY),
                              (.4,"Threshold","0.4",RED),(.401187,"Prediction","0.401187",TEAL)]:
    if x != .4:
        a.scatter(x,.4,c=col,s=22,zorder=3)
    a.text(x,.70,label,ha="center",va="bottom",fontsize=8,color=col)
    a.text(x,.08,number,ha="center",fontsize=8)

b = fig.add_axes([.681,.235,.278,.24])
b.set_title("Subsequent output spike counts",loc="left",fontsize=9,pad=6)
for pos, values, color in [(0,(14,14),NAVY),(1,(10,13),TEAL)]:
    for offset, value, fill in zip([-.15,.15],values,["white",color]):
        x=pos+offset
        b.bar(x,value,width=.24,facecolor=fill,edgecolor=color,lw=1)
        b.text(x,value+.5,str(value),ha="center",fontsize=8,color=color)
b.set(xlim=(-.53,1.53),ylim=(0,17),yticks=[0,7,14],xticks=[0,1],
      xticklabels=["Simulated: left","Predicted: right"])
b.tick_params(length=2.5,labelsize=8)
from matplotlib.patches import Patch
b.legend(handles=[Patch(fc="white",ec=GREY,label="Output 1"),Patch(fc=GREY,label="Output 2")],
         bbox_to_anchor=(.5,-.25),loc="upper center",ncol=2,frameon=False,fontsize=8)
for ext in ("png","pdf","svg"):
    fig.savefig(OUT / f"04_prediction_plate.{ext}",dpi=240,facecolor="white")
