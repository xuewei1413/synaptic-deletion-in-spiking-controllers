"""Local research figures from sealed paired tables and selected saved traces."""

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
import numpy as np
from PIL import Image

PROJECT=Path(__file__).resolve().parents[3]
STUDY=PROJECT/"snn_mechanism_study"
ROOT=STUDY/"results/E3_A_M1_boundary_analysis_20261026T060928_b1a00d"
SOURCE=STUDY/"results/E3_A_M1_boundary_measurement_20261026T032924_6c267d"
DETAIL=ROOT/"detail/attempt_d10b5771c42942f2903a75fac686a5b7"
COLORS=["#007B83", "#C55B25", "#537AC0", "#923F73"]
MARKERS=["o","s","^","D"]


def read(path):return json.loads(path.read_text(encoding="utf-8"))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check_unit(path):
    receipt=read(path/"completion.json")
    # Source units use a filename-to-sha256 mapping under files.
    for name, value in receipt["files"].items():
        expected=value if isinstance(value,str) else value["sha256"]
        if digest(path/name)!=expected:raise ValueError("Sealed file differs: "+name)


def main():
    check_unit(ROOT);check_unit(DETAIL)
    font=Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=str(font)).get_name(),
        "font.size":10,"axes.titlesize":12,"axes.labelsize":10,"axes.unicode_minus":False,
        "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,
        "savefig.facecolor":"white","figure.facecolor":"white","axes.linewidth":.65})
    d=read(ROOT/"derived.json");rows=d["main_grid"]
    plan=read(SOURCE/"plan.json")
    anchors=sorted(plan["anchors"],key=lambda a:(a["network_seed"],a["id"]))
    labels={a["id"]:f"A{i+1:02d}" for i,a in enumerate(anchors)}
    out=ROOT/"figures"/("attempt_"+uuid4().hex);out.mkdir(parents=True)
    manifest={}
    def save(fig,name,caption):
        fig.canvas.draw()
        for extension in ("png","pdf"):
            path=out/(name+"."+extension)
            fig.savefig(path,dpi=200,facecolor="white")
            item=dict(sha256=digest(path),bytes=path.stat().st_size)
            if extension=="png":
                with Image.open(path) as im:item.update(pixels=list(im.size),dpi=list(im.info.get("dpi",[])))
            manifest[path.name]=item
        manifest[name]={"caption":caption}
        plt.close(fig)

    cmap=LinearSegmentedColormap.from_list("paired_loss",["#267B73","#F9FAFB","#BE413A"])
    fig,axes=plt.subplots(2,3,figsize=(14,13),layout="constrained",sharey=True)
    lookup={(r["anchor_id"],r["direction"],r["phase"],r["coverage"],r["duration"]):r for r in rows}
    for pi,phase in enumerate((1,15)):
        for ki,k in enumerate((1,3,6)):
            ax=axes[pi,ki]
            grid=np.array([[lookup[a["id"],direction,phase,k,w]["loss"] for direction in (0,1) for w in (1,3,10)] for a in anchors])
            im=ax.imshow(grid,aspect="auto",interpolation="nearest",cmap=cmap,norm=TwoSlopeNorm(0,-1,1))
            ax.set_title(f"{'ABC'[ki] if pi==0 else 'DEF'[ki]}  第{phase}内部步开始 · 覆盖{k}步",loc="left",pad=10)
            ax.set_xticks(range(6),["0 / 1","0 / 3","0 / 10","1 / 1","1 / 3","1 / 10"])
            ax.set_yticks(range(32),[labels[a["id"]]+(" *" if not lookup[a["id"],0,phase,k,1]["baseline_cap"] else "") for a in anchors],fontsize=8)
            ax.tick_params(axis="both",length=0)
            ax.axvline(2.5,color="#37434B",lw=1)
            for y in (7.5,15.5,23.5):ax.axhline(y,color="#37434B",lw=1)
            for ai,a in enumerate(anchors):
                for j,(di,w) in enumerate(( (di,w) for di in (0,1) for w in (1,3,10) )):
                    r=lookup[a["id"],di,phase,k,w]
                    if r["lost_steps"]>0:ax.plot(j,ai,".",color="#262626",ms=2)
                    elif r["lost_steps"]<0:ax.text(j,ai,"+",ha="center",va="center",fontsize=6,color="#164E46")
            ax.set_xlabel("偏向动作 / 持续窗口数")
            if ki==0:ax.set_ylabel("起点：每8行为一个母网络（100–103）")
    cb=fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.64,pad=.02)
    cb.set_label("配对存活损失 L（负值为改善）")
    fig.suptitle("完整容许条件图：1,152个定向操作条件",fontsize=17)
    fig.supxlabel("黑点：比同一起点原网更早终止；+：存活改善。*：原网本来失败，不能按达上限判定新增失败。\n横纵轴只表示已测档位，颜色不插值；A01–A32的状态与原始编号见起点表。",fontsize=9)
    save(fig,"01_full_condition_map","32起点×2方向×2时段×3覆盖×3时长的全部配对损失；保留背景失败、改善和重复网格。")

    fig,axes=plt.subplots(1,2,figsize=(12,5.2),layout="constrained")
    for si,seed in enumerate(range(261022100,261022104)):
        values=[]
        for w in (1,3,10):
            part=[r for r in rows if r["network_seed"]==seed and r["duration"]==w and r["baseline_cap"]]
            values.append(100*sum(r["extra_failure"] for r in part)/len(part))
        axes[0].plot([1,3,10],values,marker=MARKERS[si],color=COLORS[si],label=f"网络{seed%1000}",lw=1.7)
    axes[0].set(xlabel="操作持续窗口数",ylabel="原网成功条件中的新增失败比例（%）",xticks=[1,3,10],ylim=(-3,103))
    axes[0].set_title("A  持续时间：四个母网络分别显示",loc="left")
    axes[0].legend(frameon=False,ncol=2)
    for ki,k in enumerate((1,3,6)):
        part=[r for r in rows if r["coverage"]==k and r["baseline_cap"]]
        values=[100*sum(r["extra_failure"] for r in part if r["duration"]==w)/sum(r["duration"]==w for r in part) for w in (1,3,10)]
        axes[1].plot([1,3,10],values,marker=MARKERS[ki],color=COLORS[ki],ls=["-","--",":"][ki],lw=1.8,label=f"每窗覆盖{k}内部步")
    axes[1].set(xlabel="操作持续窗口数",ylabel="原网成功条件中的新增失败比例（%）",xticks=[1,3,10],ylim=(-3,103))
    axes[1].set_title("B  覆盖范围：3步与6步的曲线重合",loc="left")
    axes[1].legend(frameon=False)
    for ax in axes:ax.grid(axis="y",color="#E1E5E8",lw=.6);ax.set_axisbelow(True)
    fig.suptitle("持续的动作偏向，比单次输出改变量更能区分损伤",fontsize=16)
    fig.supxlabel("每个点是同一母网络或覆盖档下的重复条件汇总；连线只连接1、3、10三个实测档，不表示中间值已测。\n总计：10/372、86/372、358/372新增失败。四网为开发样本，不绘制把条件当独立样本的置信区间。",fontsize=9)
    save(fig,"02_duration_and_coverage","分别保留四母网络；覆盖3和6步的控制轨迹逐对完全一致。")

    fig,axes=plt.subplots(2,2,figsize=(11,8.3),layout="constrained",sharex=True,sharey=True)
    for ax,seed in zip(axes.flat,range(261022100,261022104)):
        for wi,w in enumerate((1,3,10)):
            part=[r for r in rows if r["network_seed"]==seed and r["duration"]==w]
            ax.scatter([r["fixed_first_favored_margin_delta"] for r in part],[r["loss"] for r in part],
                s=25,marker=MARKERS[wi],facecolors="none",edgecolors=COLORS[wi],alpha=.6,lw=.8,label=f"持续{w}窗")
        ax.axhline(0,color="#8E989E",lw=.7)
        ax.set_title(f"网络{seed%1000} · 288个条件",loc="left")
        ax.set(xlim=(.5,8.5),ylim=(-.18,1.04),xticks=range(1,9))
    for ax in axes[-1]:ax.set_xlabel("首窗朝指定方向的计数差改变量")
    for ax in axes[:,0]:ax.set_ylabel("完整剩余存活损失 L")
    axes[0,0].legend(frameon=False,fontsize=9)
    fig.suptitle("同样大的首窗输出变化，可以对应不同控制后果",fontsize=16)
    fig.supxlabel("首窗改变量来自配对固定输入分支；每个点均保留，完全重合点不加抖动。颜色与形状共同区分持续时间。\n横轴是观察到的受扰响应，不是未经测试的事前预测；负损失表示原网失败起点上的改善。",fontsize=9)
    save(fig,"03_first_output_vs_damage","全部1152条件按四母网络显示；重合和零损失不抖动，不拟合预测线。")

    audit=read(SOURCE/read(SOURCE/"progress.json")["analysis"]/"audit.json")
    examples=read(DETAIL/"examples.json");summary=read(DETAIL/"summary.json")
    ids=[summary["weakest_failure"]["case_id"],read(ROOT/"examples.json")["same_counts_different_state"]["safe"],read(ROOT/"examples.json")["same_counts_different_state"]["hurt"]]
    all_cases={c["id"]:c for c in plan["cases"]}
    shams={(c["anchor_id"],c["mode"]):c["id"] for c in plan["cases"] if c["is_sham"]}
    used={}
    def trace(cid):
        unit=SOURCE/audit["branches"][cid]["unit"]
        if digest(unit/"completion.json")!=audit["branches"][cid]["sha256"]:raise ValueError("Raw receipt differs")
        used[cid]=dict(receipt_sha256=digest(unit/"completion.json"),trajectory_sha256=digest(unit/"trajectory.npz"))
        with np.load(unit/"trajectory.npz",allow_pickle=False) as z:
            return {k:z[k] for k in ("counts","actions","environment_state_after","environment_states")}
    fig,axes=plt.subplots(3,3,figsize=(14,9.3),layout="constrained")
    for ci,cid in enumerate(ids):
        r=examples[cid]["row"];a=trace(cid);b=trace(shams[(r["anchor_id"],"closed_loop")])
        col="#007B83" if r["strict_preserved"] else "#BE413A"
        for data,label,color,ls in ((b,"零操作","#697780","--"),(a,"受扰",col,"-")):
            n=len(data["actions"]);x=np.arange(1,n+1)
            axes[0,ci].step(x[:20],(data["counts"][:20,-1]-data["counts"][:20,-2]),where="post",color=color,ls=ls,label=label,lw=1.3)
            axes[1,ci].plot(x[:60],data["environment_state_after"][:60,2]/(12*np.pi/180),color=color,ls=ls,lw=1.5)
            state=data["environment_state_after"]
            distance=np.maximum(np.abs(state[:,2])/(12*np.pi/180),np.abs(state[:,0])/2.4)
            axes[2,ci].plot(x,distance,color=color,ls=ls,lw=1.2)
            axes[2,ci].plot(n,distance[-1],marker="o" if label=="零操作" or r["strict_preserved"] else "^",ms=4,color=color,mfc="white")
        axes[0,ci].set_title(["A  一次计数变化后，62步终止","B  同样的首窗变化：维持控制","C  同样的首窗变化：15步终止"][ci],loc="left",fontsize=11)
        axes[0,ci].set(xlim=(.5,20.5),ylim=(-8,9),xlabel="干扰起点后的环境步")
        axes[0,ci].axhline(0,color="#AAA",lw=.6)
        axes[1,ci].set(xlim=(0,60),ylim=(-1.15,1.15),xlabel="干扰起点后的环境步")
        axes[2,ci].set(xlim=(0,500),ylim=(0,1.15),xlabel="干扰起点后的环境步")
        for ri in (1,2):axes[ri,ci].axhline(1,color="#B4BDC3",lw=.7,ls=":")
        axes[1,ci].axhline(-1,color="#B4BDC3",lw=.7,ls=":")
        for ri in (0,1):axes[ri,ci].axvspan(0,r["duration"],color="#EDF1F3",zorder=-1)
        axes[2,ci].text(.97,.94,f"受扰/原网：{r['remaining_steps']}/{r['reference_steps']}步",ha="right",va="top",transform=axes[2,ci].transAxes,fontsize=9)
        axes[0,ci].legend(frameon=False,fontsize=8,ncol=2,loc="upper left")
    axes[0,0].set_ylabel("输出计数差 n1 − n0")
    axes[1,0].set_ylabel("杆角 / 终止杆角")
    axes[2,0].set_ylabel("max(|杆角|/角限, |位置|/位置限)")
    fig.suptitle("边界案例：相同局部改变，不代表相同任务后果",fontsize=16)
    fig.supxlabel("A：网络103，第99步，偏向0，仅操作1窗。B/C：同网、同操作（偏向1，后段1内部步，持续10窗），\n首窗均由16:18变为15:18，起点分别为259/33步。阴影为操作期；仅画保存轨迹，不延长失败分支。案例按最大损失差选取。",fontsize=8.7)
    save(fig,"04_saved_boundary_cases","A显示单事件到延迟失败，B/C为预定精确首窗计数匹配下的最大后果差案例；闭环首次动作分歧后输入也不同。")

    mapping=[dict(label=labels[a["id"]],**a) for a in anchors]
    (out/"anchor_labels.json").write_text(json.dumps(mapping,ensure_ascii=False,indent=2),encoding="utf-8")
    shutil.copy2(__file__,out/"figures.py")
    provenance=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),destination="local exploratory research report; no journal compliance claim",
        analysis_receipt=digest(ROOT/"completion.json"),detail_receipt=digest(DETAIL/"completion.json"),
        source_code_sha256=digest(Path(__file__)),font_sha256=digest(font),numpy=np.__version__,matplotlib=matplotlib.__version__,
        no_simulation=True,raw_units_used=used,exports=manifest,
        transformations="No interpolation, smoothing, fitting, jitter, or censoring extension; discrete grouping and saved traces only",
        uncertainty="four seen mother networks, repeated grids; no independent-condition confidence intervals")
    (out/"figure_manifest.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding="utf-8")
    print(out)


if __name__=="__main__":main()
