"""Figure 1: task, paired intervention and two scoring protocols (schematic)."""
from matplotlib.patches import Rectangle
from render import OUT, plt

ink, grey, pale, orange = "#292D30", "#656C70", "#CCD1D3", "#B44716"
fig = plt.figure(figsize=(10, 6.1), facecolor="white")
a = fig.add_axes([0, 0, 1, 1], xlim=(0, 120), ylim=(0, 73.2), aspect="equal")
a.axis("off")

def txt(x, y, s, size=9, align="left", color=ink, bold=False):
    a.text(x,y,s,fontsize=size,ha=align,va="center",color=color,
           weight="bold" if bold else "normal")

def seg(xs, ys, color=grey, lw=.85, **kw):
    a.plot(xs,ys,color=color,lw=lw,**kw)

def arrow(p,q,color=grey,curve=0):
    a.annotate("",xy=q,xytext=p,arrowprops=dict(arrowstyle="-|>",lw=.85,
               color=color,mutation_scale=8,shrinkA=1,shrinkB=1,
               connectionstyle=f"arc3,rad={curve}"))

def title(x,y,letter,s):
    txt(x,y,letter,14,bold=True)
    txt(x+4,y,s,12,bold=True)

def dot(x,y,fill="white",edge=grey,size=45,marker="o"):
    a.scatter(x,y,s=size,marker=marker,facecolors=fill,edgecolors=edge,lw=.95,zorder=3)

title(3,69,"A","控制网络怎样维持小车平衡")
# The return arrow carries the chosen force back to the cart.
a.add_patch(Rectangle((6,53.3),7,2.6,fc="#EDF0F0",ec=ink,lw=1))
for x in (7.3,11.7):dot(x,52.6,grey,size=17)
seg([3.8,16],[51.8,51.8]);seg([9.5,12.4],[55.9,63.3],ink,2)
dot(9.5,55.9,ink,size=11)
txt(9.5,48.8,"小车与倒立摆",9,"center")
arrow((16,56),(29,56))
txt(22,60.4,"位置、车速",8,"center")
txt(22,58,"杆角、角速度",8,"center")
for y in (53,56,59):dot(32,y,size=26)
txt(32,48.8,"8个输入单元",9,"center")
arrow((34,56),(42,56))
nodes=[(45,56),(50,60),(55,55),(50,52)]
for i,j in [(0,1),(1,2),(2,3),(3,0),(0,2)]:
    x,y=nodes[i];u,v=nodes[j]
    arrow((x+.12*(u-x),y+.12*(v-y)),(u-.15*(u-x),v-.15*(v-y)))
for x,y in nodes:dot(x,y,size=28)
txt(50,48.8,"118个循环隐藏单元",9,"center")
arrow((57,56),(64,56))
for y,spikes in [(58,[1,4,7]),(54,[1,3,5,8])]:
    dot(66,y,size=26);seg([68,80],[y,y],pale)
    for t in spikes:seg([68+t*1.25]*2,[y-.65,y+.65],ink,1.2)
txt(73,48.8,"2个输出单元",9,"center")
txt(73,62.2,"20个内部步内计数",8,"center",grey)
arrow((82,56),(89,56))
txt(91,58,"第二路更多：向右")
txt(91,54,"其余：向左")
seg([104,112,112,9.5],[56,56,44.3,44.3]);arrow((9.5,44.3),(9.5,46.7))
txt(61,42.2,"执行一次施力，更新小车和杆的状态",8,"center",grey)
dot(21,44.3,"white",orange,32,"D");txt(21,41.6,"检查点",8,"center",orange)
seg([3,117],[38.8,38.8],pale,.65)

title(3,35.4,"B","同一检查点的配对干预")
title(63,35.4,"C","从回合成败到网络评分")
txt(3,31.2,"复制同一份神经状态与小车状态",8.5,color=grey)
dot(5,20.1,"white",orange,36,"D")
seg([6,9],[20.1,20.1]);seg([9,9],[13.1,27.1])
for y,text in [(27.1,"原网络实测"),(20.1,"删边网络实测"),(13.1,"删边后果预测")]:
    arrow((9,y),(13,y)); txt(14.2,y,text,10)
for x,top,bottom,lab in [(33,27.1,20.4,"删边改变了什么"),(33,19.8,13.1,"预测与实测是否一致")]:
    seg([x,x+1,x+1,x],[top,top,bottom,bottom],grey)
    txt(x+2.5,(top+bottom)/2,lab,9)
txt(3,6.9,"逐步对照：输出计数、施力方向和首次越界时刻。",8.5,color=grey)

txt(63,31.2,"每列一个回合（示意）",8.5,color=grey)
txt(63,26.9,"删边后的保持率",10,bold=True)
txt(63,22.6,"原网");txt(63,18.3,"删边后")
xs=[78,81.6,85.2,88.8,92.4]
for x,ok,ret in zip(xs,[1,1,0,1,1],[1,0,None,1,1]):
    if ok:seg([x,x],[19.2,21.7],pale,.7)
    dot(x,22.6,grey if ok else "white",size=32)
    if ret is None:seg([x-.48,x+.48],[18.3,18.3],grey)
    else:dot(x,18.3,grey if ret else "white",size=32)
txt(96,20.2,"3 / 4",14,bold=True)
txt(104.2,20.2,"原成功回合中",8,color=grey)
txt(63,13.6,"改变初态后的完成率",10,bold=True)
txt(63,9.6,"新初态")
for x,ok in zip(xs,[1,0,1,0,1]):dot(x,9.6,grey if ok else "white",size=32)
txt(96,9.6,"3 / 5",14,bold=True)
txt(104.2,9.6,"全部新回合中",8,color=grey)
txt(63,4.5,"实心：完成　 空心：越界　 短线：不计入保持率",8,color=grey)

for ext in ("svg","pdf","png"):
    fig.savefig(OUT/f"01_controller_plate.{ext}",dpi=240,facecolor="white")
