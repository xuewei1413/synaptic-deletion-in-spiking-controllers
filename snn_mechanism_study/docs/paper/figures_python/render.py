"""Render five manuscript figures from the frozen study outputs; no simulation."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Rectangle

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2] / "results"
NAVY, TEAL, RED, GREY = "#243744", "#00786F", "#A64321", "#66737B"
plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 10,
                     "text.color": NAVY, "axes.labelcolor": NAVY,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "pdf.fonttype": 42,
                     "axes.unicode_minus": False})
sources = set()


def path(pattern):
    f, = ROOT.glob(pattern)
    sources.add(f.relative_to(ROOT).as_posix())
    return f


def arr(pattern, name):
    with np.load(path(pattern)) as f:
        return f[name]


def data(pattern):
    return json.loads(path(pattern).read_text(encoding="utf-8"))


def page(n, title, sub, h=6):
    fig = plt.figure(figsize=(11, h))
    fig.text(.055, .94, f"{n:02d}  /  {title}", fontsize=18, weight="bold")
    fig.text(.055, .885, sub, fontsize=10, color=GREY)
    return fig


def save(fig, name):
    for ext in ["svg", "pdf", "png"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, facecolor="white")
    book.savefig(fig)
    plt.close(fig)


def blank(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    return ax


def line(ax, x, y, s, **kwargs):
    ax.text(x, y, s, va="center", **kwargs)


def arrow(ax, p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=GREY))


def controller():
    f = page(1, "小车平衡控制与删边实验", "实验示意  /  每个决策步包含20个神经计算内部步。")
    a = blank(f, [.055, .13, .46, .67])
    b = blank(f, [.55, .13, .41, .67])
    line(a, 0, .97, "A   从观测到施力", weight="bold", fontsize=13)
    a.add_patch(Rectangle((.04,.67),.16,.08, color=TEAL))
    for x in [.07,.17]:
        a.add_patch(Circle((x,.65),.015,color=NAVY))
    a.plot([.12,.18],[.75,.89],lw=3,color=NAVY)
    a.plot([.01,.23],[.63,.63],color=GREY)
    line(a,.29,.74,"小车位置与车速\n杆角与角速度")
    arrow(a,(.43,.67),(.43,.57))
    line(a,.02,.51,"8个输入",color=TEAL)
    line(a,.31,.51,"118个循环隐藏单元",color=TEAL)
    line(a,.78,.51,"2个输出",color=TEAL)
    arrow(a,(.18,.51),(.29,.51)); arrow(a,(.65,.51),(.76,.51))
    for y,label,ticks in [(.34,"输出1",[2,7,16]),(.22,"输出2",[2,5,9,17])]:
        line(a,.02,y,label)
        a.hlines(y,.20,.73,color="#D4DBDB")
        for k in ticks:
            a.vlines(.20+.53*k/20,y-.026,y+.026,color=NAVY,lw=2)
        line(a,.77,y,f"{len(ticks)} 次")
    line(a,.02,.06,"示例：第二路更多，向右施力；否则向左。")
    line(b,0,.97,"B   同一检查点的两种比较",weight="bold",fontsize=13)
    for y,t,s in [(.77,"起点相同","复制膜电位、发放状态和小车状态。"),
                  (.49,"测量删边的影响","原网络与完整删边网络分别施力。"),
                  (.21,"核验预测","将差分预测与完整删边网络逐步对照。")]:
        line(b,.02,y,t,color=TEAL,weight="bold",fontsize=12)
        line(b,.02,y-.105,s)
    f.text(.055,.055,"闭环：每个分支执行自己的动作，并以更新后的小车和杆的状态产生下一次观测。",color=GREY)
    save(f,"01_controller")


def history():
    f=page(2,"相同的首个发放差异，不同的首次施力分歧","网络107  /  当前均用强非均匀权值，同一删边集；两行仅交换此前积累的隐藏膜电位。")
    for h,label in enumerate(["固定幅值历史","强非均匀历史"]):
        base=f"M1_weight_state_cross_20261119_v1/truth/n261300107_w1h{h}d"
        spikes=[np.unpackbits(arr(base+f"{d}.npz","closed_spikes"),axis=-1,bitorder="little") for d in [0,1]]
        actions=[arr(base+f"{d}.npz","closed_actions") for d in [0,1]]
        counts=[arr(base+f"{d}.npz","closed_counts") for d in [0,1]]
        w,k,j=np.argwhere(spikes[0][0:1,:,8:126]!=spikes[1][0:1,:,8:126])[0]; j+=8
        first=np.flatnonzero(actions[0][:2]!=actions[1][:2])[0]
        y=.56-.36*h
        a=f.add_axes([.12,y,.34,.17])
        a.set_title(f"{label}   /   隐藏神经元 {j}",loc="left",fontsize=11)
        a.axvspan(k+.68,k+1.32,color="#F9DCCF")
        for d in [0,1]:
            a.vlines(1+np.flatnonzero(spikes[d][w,:,j]),1-d-.2,1-d+.2,color=[NAVY,TEAL][d],lw=2)
        a.set(yticks=[1,0],yticklabels=["不删边","删边"],xticks=[1,5,10,15,20],xlim=(.5,20.5),ylim=(-.5,1.5))
        a.set_xlabel(f"首个决策时段的内部步（底色：第{k+1}步）",fontsize=9)
        b=blank(f,[.51,y-.025,.46,.24])
        for t in range(2):
            x=.01+.48*t
            line(b,x,.93,f"第{t+1}个决策时段",weight="bold",color=RED if t==first else NAVY)
            for d,role in enumerate(["原","删"]):
                l,r=counts[d][t]; act=["左","右"][int(actions[d][t])]
                line(b,x,.62-.28*d,f"{role}  ({l}, {r})  {act}")
    f.text(.055,.055,"右侧为两个输出神经元的实际发放计数与施力方向。两份历史下，删边分支均在第74步失败。",color=GREY)
    save(f,"02_history")


def pathway():
    f=page(3,"恢复上游发放，再检验它经过的下游连接","13号 → 63号；63号抑制126号输出单元。左侧为案例A的固定输入重放，右侧为四个案例的闭环结果。")
    for i,(role,title) in enumerate([("baseline","不恢复"),("restore","恢复 13 → 63"),("restore_block","恢复后阻断 63 → 126")]):
        a=f.add_axes([.16,.62-i*.205,.32,.12])
        s=arr(f"E4_M1_pathway_*/truth/A__{role}__f/*/curves.npz","dense_spikes")[0]
        for j,y in [(63,1),(126,0)]:
            a.vlines(np.flatnonzero(s[:,j])+1,y-.22,y+.22,color=[TEAL,NAVY][y],lw=2)
        a.axvspan(2.7,3.3,color="#E1F0EE"); a.axvspan(3.7,4.3,color="#F7E5D9")
        a.set(xlim=(.5,20.5),ylim=(-.5,1.5),xticks=[1,3,4,10,20],yticks=[1,0],yticklabels=["63号隐藏","126号输出"])
        a.set_title(title,loc="left",fontsize=10)
        if i==2:a.set_xlabel("内部步")
    a=f.add_axes([.62,.25,.33,.47])
    for i,(u,v) in enumerate([(103,24),(111,18),(25,446),(258,449)]):
        a.plot([u,v],[i,i],color="#AFBDBD");a.scatter(u,i,c=NAVY,s=28)
        a.scatter(v,i,c=RED if i<2 else TEAL,marker="x" if i<2 else "s",s=48)
        for n,off in [(u,9),(v,-14)]:a.annotate(str(n),(n,i),xytext=(0,off),textcoords="offset points",ha="center",fontsize=9)
    a.set(yticks=range(4),yticklabels=list("ABCD"),ylim=(3.5,-.5),xlim=(0,485),xlabel="检查点后维持的决策步数")
    a.set_title("四条预选路径：恢复前后",loc="left",fontsize=12)
    f.text(.60,.10,"圆点：不恢复　　叉：恢复后越界　　方块：完成",fontsize=9)
    f.text(.055,.045,"独立验证：16个条件中9个符合路径筛选标准。单边恢复后，8例运行时长不变，1例更早失败。",color=GREY)
    save(f,"03_pathway")


def prediction():
    f=page(4,"同一时长可以有不同结局，同一结局也可能预测错动作","左：检查点后第403至442步的预测与实测。右：另一回合中，预测膜电位越过阈值而实际没有发放。")
    for i,(op,ref) in enumerate([("z","baselines/c09"),("w11_h033_p06_k02","forecasts/c09__w11_h033_p06_k02")]):
        q=arr(f"E5C_M1_prospective_*/{ref}/*/curves.npz","environment_state_after")
        z=arr(f"E5C_M1_truth_*/truth/c09__{op}/*/curves.npz","environment_state_after")
        assert len(q)==len(z)==442
        for c,(k,t,lim,scale) in enumerate([(0,"小车位置 (m)",2.4,1),(2,"杆角 (°)",12,180/np.pi)]):
            a=f.add_axes([.09+.275*c,.56-.34*i,.205,.20]);x=np.arange(403,443)
            a.plot(x,q[-40:,k]*scale,color=TEAL);a.plot(x[::4],z[-40::4,k]*scale,"o",mfc="none",mec=NAVY,ms=4)
            a.plot(x[-1],z[-1,k]*scale,"o",mfc="white",mec=NAVY,ms=4)
            for v in [-lim,lim]:a.axhline(v,color=RED,ls=":",lw=1)
            a.set(ylim=(-1.22*lim,1.22*lim),xticks=[403,422,442])
            a.set_title((["不干预","所选干预"][i])+" · "+t,fontsize=10)
            if c==0:
                a.text(.04,.79,f"末步：{z[-1,k]:.4f} m", transform=a.transAxes,
                       color=RED if abs(z[-1,k])>lim else TEAL, fontsize=9)
            if i:a.set_xlabel("检查点后的决策步",fontsize=9)
    b=f.add_axes([.66,.54,.29,.18]);b.axvline(.4,color=RED,ls="--");b.scatter([.399006,.401187],[0,0],c=[NAVY,TEAL])
    b.set(ylim=(-.5,.5),yticks=[],xticks=[.399006,.4,.401187],xticklabels=["0.399006","0.4","0.401187"],xlim=(.3986,.4017))
    b.set_title("弱权值变化反例：阈值前电位",loc="left",fontsize=11)
    for x,t in [(.399006,"实测"),(.4,"阈值"),(.401187,"预测")]: b.text(x,.19,t,ha="center",fontsize=9)
    b=blank(f,[.65,.17,.32,.29])
    line(b,0,.84,"随后两路输出计数",weight="bold")
    line(b,0,.58,"实测   (14, 14)   向左   第354步失败")
    line(b,0,.32,"预测   (10, 13)   向右   第339步失败")
    f.text(.055,.065,"左：线为预测，空心点为实测，虚线为任务边界。小车左界为 −2.4 m；不干预在最后一步越界。",color=GREY)
    save(f,"04_prediction")


def scores():
    f=page(5,"评分在独立样本上的误差与网络间的差异","A、B：同一种能力在两批样本上的预测和实测。C：保留全部连接与删除部分连接，比较的是不同能力。",5.0)
    def load(tag):
        return (data(f"*{tag}*/A_scores_sealed/*/record.json")["scores"],data(f"*{tag}*/B_truth_scores.json"))
    r,s=load("RC1");g,h=load("GF2")
    R,S,G,H=[np.array(o[k])[:,-1]*100 for o,k in [(r,"rho"),(s,"rho"),(g,"probabilities"),(h,"probabilities")]]
    J=np.array(h["probabilities"])[:,1:].mean(axis=1)*100
    for i,(x,y,title) in enumerate([(R,S,"A   20%删边保持率"),(G,H,"B   三项同时偏移完成率"),(S,J,"C   同一网络的两种能力")]):
        a=f.add_axes([.078+i*.32,.24,.22,.49]);a.set_aspect("equal")
        if i<2:a.plot([0,100],[0,100],color=GREY,ls="--",lw=.8)
        a.scatter(x,y,s=34,edgecolors=TEAL,facecolors="none",lw=1.4)
        a.set(xlim=(-4,104),ylim=(-4,104),xticks=[0,50,100],yticks=[0,50,100],xlabel=["A组预测 (%)","A组预测 (%)","20%删边保持率 (%)"][i],ylabel="B组独立实测 (%)" if i<2 else "四类偏移平均完成率 (%)")
        a.set_title(title,fontsize=10,loc="left")
        if i==1:a.annotate("101 / 103",(x[1],y[1]),xytext=(-52,-16),textcoords="offset points",fontsize=8)
        if i==2:
            for j in [1,3]:a.annotate(str(100+j),(x[j],y[j]),xytext=(4,-11),textcoords="offset points",fontsize=9)
        if i<2:a.text(.03,.04,f"平均绝对误差 {np.abs(x-y).mean():.2f} 个百分点",transform=a.transAxes,fontsize=8)
    f.text(.055,.055,"每点一个网络，每组64个基准初态。B中101与103重合。C采用四类偏移等权平均，不是B的单项完成率。",color=GREY)
    save(f,"05_scores")


if __name__=="__main__":
    with PdfPages(OUT/"manuscript_figures.pdf") as book:
        for draw in [controller,history,pathway,prediction,scores]:draw()
    (OUT/"data_sources.txt").write_text("\n".join(sorted(sources))+"\n",encoding="utf-8")
