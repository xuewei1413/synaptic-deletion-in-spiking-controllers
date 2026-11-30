"""Manuscript overview. All spike trains, connections and episode dots are schematic."""
from matplotlib.path import Path
from matplotlib.patches import PathPatch, FancyBboxPatch
from render import OUT, plt

fig=plt.figure(figsize=(8.6,5.05),facecolor="white")
ax=fig.add_axes([0,0,1,1],xlim=(0,136),ylim=(0,80),aspect="equal")
ax.axis("off")
K,G,L,A="#263137","#57666B","#CAD1D2","#AE491E"
NOTE="#475458"

def text(x,y,s,size=8,align="left",c=K,weight="normal"):
    ax.text(x,y,s,ha=align,va="center",fontsize=size,color=c,weight=weight)

def stroke(p,q,c=G,w=.8,**kwargs):
    ax.plot([p[0],q[0]],[p[1],q[1]],color=c,lw=w,solid_capstyle="round",**kwargs)

def arrow(p,q,c=G,w=.8):
    ax.annotate("",xy=q,xytext=p,arrowprops=dict(arrowstyle="-|>",color=c,
                mutation_scale=7,lw=w,shrinkA=0,shrinkB=0))

def bez(points,c=G,w=.83):
    path=Path(points,[Path.MOVETO,Path.CURVE4,Path.CURVE4,Path.CURVE4])
    ax.add_patch(PathPatch(path,fc="none",ec=c,lw=w,capstyle="round"))

def mark(x,y,fill="white",edge=G,r=21,m="o"):
    ax.scatter([x],[y],s=r,marker=m,edgecolor=edge,facecolor=fill,lw=.82,zorder=3)

def heading(x,y,n,title):
    text(x,y,n,12,weight="bold");text(x+4.5,y,title,11)

heading(4,75,"A","感知、施力与环境反馈")
# Environment, controller and readout share one horizontal baseline.
ax.add_patch(FancyBboxPatch((9.3,57.2),11,2.8,boxstyle="round,pad=0,rounding_size=.45",
                            fc="#E8EDEE",ec=K,lw=1))
for x in [11.5,18.2]:mark(x,56.35,K,K,17)
stroke((6,55.4),(23.8,55.4),L)
stroke((14.8,59.5),(18.5,69.5),K,1.65);mark(14.8,59.5,"white",K,11)
text(14.8,52.4,"小车与倒立摆",align="center")
arrow((24.9,61),(35,61));text(30,66.1,"位置、车速",7,"center",G);text(30,63.7,"杆角、角速度",7,"center",G)
# Small directed recurrent motif, with external input and output populations.
inp=[(40,65),(40,61),(40,57)]
hid=[(53,64.3),(60,66.2),(65.5,61),(58.7,56.3),(51.5,58)]
out=[(77,63.5),(77,58.5)]
for i,j in [(0,0),(1,0),(1,4),(2,3)]:stroke(inp[i],hid[j],L,.72)
for i,j in [(0,1),(1,2),(2,3),(3,4),(4,0),(0,3)]:
    x,y=hid[i];u,v=hid[j]
    arrow((x+.12*(u-x),y+.12*(v-y)),(u-.15*(u-x),v-.15*(v-y)),G,.65)
for i,j in [(1,0),(2,0),(2,1),(3,1)]:stroke(hid[i],out[j],L,.72)
for x,y in inp+hid+out:mark(x,y,"white",K,19)
for x,s in [(40,"输入 · 8"),(58.7,"循环隐藏层 · 118"),(77,"输出 · 2")]:text(x,52.4,s,8,"center")
for label,y,spikes in [("1",63.5,[2,7,11]),("2",58.5,[2,4,8,12])]:
    text(79.7,y,label,7.5,"center")
    stroke((81,y),(97,y),L)
    for t in spikes:stroke((80+t*1.19,y-.25),(80+t*1.19,y+1.15),K,.98)
text(88,67.6,"20个内部步",7,"center",G)
arrow((98.5,61),(103.4,61))
text(106,62.8,"第二路更多，向右");text(106,59.1,"其余向左")
# A continuous return line, interrupted only by its direct label.
bez([(124,61),(131,61),(131,46.6),(123,46.6)])
stroke((123,46.6),(76,46.6))
text(64,46.6,"施力后重新观测",7.6,"center",G)
stroke((52.3,46.6),(17.5,46.6))
bez([(17.5,46.6),(15.4,46.6),(14.8,47.1),(14.8,48.7)])
arrow((14.8,48.7),(14.8,50.35))
mark(33,46.6,"white",A,22,"D");text(33,43.9,"检查点",7.1,"center",A)

heading(4,36,"B","从同一状态分支")
heading(72,36,"C","两种能力的计分方式")
text(4,31.8,"神经状态、小车与杆的运动状态均相同",7.2,c=NOTE)
text(72,31.8,"每列为一个回合，点阵仅示意计分",7.2,c=NOTE)
mark(6,19,"white",A,22,"D")
stroke((7.1,19),(10.5,19));stroke((10.5,11.5),(10.5,26.5))
for y,s in [(26.5,"原网络仿真"),(19,"删边网络仿真"),(11.5,"差分预测器预报")]:
    arrow((10.5,y),(15,y));text(17,y,s,8.5)
for y1,y2,s in [(26.5,19.25,"测量删边影响"),(18.75,11.5,"核验预测")]:
    mid=(y1+y2)/2
    bez([(37,y1),(39.2,y1),(37.2,mid),(40,mid)])
    bez([(40,mid),(37.2,mid),(39.2,y2),(37,y2)])
    text(42,mid,s,8,c=NOTE)
text(4,5,"比较输出计数、施力方向及越界时刻。",7.3,c=NOTE)

xs=[94.5,98.2,101.9,105.6,109.3]
text(72,27.2,"结构鲁棒性",8.8,weight="bold")
text(72,22.4,"不删边",7.7,c=NOTE);text(72,18.3,"删边后",7.7,c=NOTE)
for x,base,ret in zip(xs,[1,1,0,1,1],[1,0,None,1,1]):
    if base:stroke((x,19.05),(x,21.65),L,.75)
    mark(x,22.4,G if base else "white",G,19)
    if ret is None:stroke((x-.52,18.3),(x+.52,18.3),L,1)
    else:mark(x,18.3,G if ret else "white",G,19)
text(116,20.4,"3 / 4",11)
text(116,17.4,"原成功回合",7,c=NOTE)
text(72,13,"改变起始条件后的完成率",8.8,weight="bold")
text(72,8.9,"新起点，不删边",7.7,c=NOTE)
for x,success in zip(xs,[1,0,1,0,1]):mark(x,8.9,G if success else "white",G,19)
text(116,9.7,"3 / 5",11);text(116,6.7,"全部新回合",7,c=NOTE)
mark(73,3.9,G,G,15);text(75,3.9,"完成",7,c=NOTE)
mark(83,3.9,"white",G,15);text(85,3.9,"越界",7,c=NOTE)
stroke((92.5,3.9),(93.7,3.9),L,1);text(95,3.9,"不计入分母",7,c=NOTE)

for ext in ("png","pdf","svg"):
    fig.savefig(OUT/f"01_controller_plate_v4.{ext}",dpi=240,facecolor="white")
