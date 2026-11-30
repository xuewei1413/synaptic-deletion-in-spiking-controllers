"""Figure 2. Aligned spike rasters and paired output count margins."""
import numpy as np
from render import OUT, arr, plt

ink, grey, light, accent = "#292D30", "#656C70", "#D9DCDE", "#B44716"
fig = plt.figure(figsize=(7.65, 3.55), facecolor="white")
fig.subplots_adjust(left=.24, right=.975, bottom=.18, top=.79, wspace=.44, hspace=.70)
grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1])
fig.text(.181,.925,"A",fontsize=14,weight="bold")
fig.text(.225,.925,"16号隐藏神经元的发放",fontsize=11)
fig.text(.64,.925,"B",fontsize=14,weight="bold")
fig.text(.684,.925,"两路输出的脉冲数差",fontsize=11)
fig.text(.68,.849,"○  不删边     ●  删边",color=grey,fontsize=8)

for h, history in enumerate(["先前权值等幅","先前权值不等幅"]):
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
    a.set(xlim=(.65,8.35),ylim=(-.55,1.55),yticks=[0,1],yticklabels=["删边","不删边"],xticks=range(1,9))
    a.spines["left"].set_visible(False);a.tick_params(axis="y",length=0)
    y=(a.get_position().y0+a.get_position().y1)/2
    fig.text(.018,y+.017,history,fontsize=9,weight="bold")
    fig.text(.018,y-.045,"形成的膜电位",fontsize=8,color=grey)
    b.axhline(0,color=light,lw=.65,ls="--")
    for t,(u,v) in enumerate(margin.T):
        b.plot([t,t],[u,v],color=grey,lw=1.1)
        b.scatter(t,u,s=67,facecolor="white",edgecolor=grey,linewidth=.95,zorder=3)
        b.scatter(t,v,s=23,color=accent if u!=v else grey,zorder=4)
    b.set(xlim=(-.43,1.43),ylim=(-.28,1.48),yticks=[0,1],yticklabels=["0  左","+1  右"],
          xticks=[0,1],xticklabels=["本次","下次"])
    b.annotate("首次分歧",(h,1),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8,color=accent)
    if h==1:
        a.set_xlabel("删边后首个决策时段的内部步",fontsize=9)
        b.set_xlabel("施力决策",fontsize=9)

for ext in ("png","svg","pdf"):
    fig.savefig(OUT/f"02_history_plate.{ext}",dpi=240,facecolor="white")
