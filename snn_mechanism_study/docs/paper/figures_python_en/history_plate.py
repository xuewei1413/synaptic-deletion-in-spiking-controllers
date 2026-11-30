"""Figure 2. Aligned spike rasters and paired output count margins."""
import numpy as np
from figure_style import OUT, arr, plt

ink, grey, light, accent = "#292D30", "#656C70", "#D9DCDE", "#B44716"
fig = plt.figure(figsize=(8.8, 3.65), facecolor="white")
fig.subplots_adjust(left=.28, right=.975, bottom=.18, top=.79, wspace=.44, hspace=.70)
grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1])
fig.text(.181,.925,"A",fontsize=14,weight="bold")
fig.text(.225,.925,"Spikes of hidden neuron 16",fontsize=11)
fig.text(.64,.925,"B",fontsize=14,weight="bold")
fig.text(.684,.925,"Output count: 2 minus 1",fontsize=11)
fig.text(.68,.849,"○  No deletion     ●  Deletion",color=grey,fontsize=8)

for h, history in enumerate(["Equal magnitudes","Strong heterogeneity"]):
    key=f"M1_weight_state_cross_20261119_v1/truth/n261300107_w1h{h}d"
    raw=[np.unpackbits(arr(key+f"{d}.npz","closed_spikes")[0],
                       axis=-1,bitorder="little") for d in (0,1)]
    events=np.argwhere(raw[0][:,8:126]!=raw[1][:,8:126])
    k,j=events[0]
    assert (k,j+8)==(2,16) and raw[1][k,16]==1
    spike=np.array([r[:8,16] for r in raw])
    counts=np.array([arr(key+f"{d}.npz","closed_counts")[:2] for d in (0,1)],dtype=int)
    margin=counts[:,:,1]-counts[:,:,0]
    actions=np.array([arr(key+f"{d}.npz","closed_actions")[:2] for d in (0,1)])
    assert np.array_equal(margin>0,actions) and np.flatnonzero(actions[0]!=actions[1])[0]==h
    a,b=(fig.add_subplot(grid[h,i]) for i in range(2))
    for ax in (a,b):
        ax.tick_params(length=2,width=.55,color=grey,labelcolor=ink,labelsize=8)
        for s in ax.spines.values():s.set_linewidth(.55)
    for d,y in [(0,1),(1,0)]:
        a.hlines(y,.68,8.32,color=light,lw=.55)
        xx=np.flatnonzero(spike[d])+1
        for x in xx:
            change=d==1 and not spike[0,x-1]
            a.vlines(x,y-.29,y+.29,color=accent if change else grey,lw=2.4 if change else 1.15)
    a.set(xlim=(.65,8.35),ylim=(-.55,1.55),yticks=[0,1],yticklabels=["Deletion","No deletion"],xticks=range(1,9))
    a.spines["left"].set_visible(False);a.tick_params(axis="y",length=0)
    y=(a.get_position().y0+a.get_position().y1)/2
    fig.text(.014,y+.025,"Prior weights",fontsize=8,color=grey)
    fig.text(.014,y-.045,history,fontsize=8.5,weight="bold")
    b.axhline(0,color=light,lw=.65,ls="--")
    for t,(u,v) in enumerate(margin.T):
        b.plot([t,t],[u,v],color=grey,lw=1.1)
        b.scatter(t,u,s=67,facecolor="white",edgecolor=grey,linewidth=.95,zorder=3)
        b.scatter(t,v,s=23,color=accent if u!=v else grey,zorder=4)
    b.set(xlim=(-.43,1.43),ylim=(-.28,1.48),yticks=[0,1],yticklabels=["0  Left","+1  Right"],
          xticks=[0,1],xticklabels=["Current","Next"])
    b.annotate("First divergence",(h,1),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8,color=accent)
    if h==1:
        a.set_xlabel("Internal step in first window after deletion",fontsize=9)
        b.set_xlabel("Force decision",fontsize=9)

for ext in ("png","svg","pdf"):
    fig.savefig(OUT/f"02_history_plate.{ext}",dpi=240,facecolor="white")
