"""Offline, data-backed SVG figures; missing conditions stay visibly missing."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .full_io import sha256, write_csv, write_json
from .full_plan import GAPS, Group, ROLES


COLORS = {"actual": "#00796b", "additive": "#ad5700", "secondary": "#365fa0"}


class Figure:
    def __init__(self, title, label):
        self.root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1000", height="740",
                               viewBox="0 0 1000 740", role="img")
        ET.SubElement(self.root, "title").text = title
        ET.SubElement(self.root, "desc").text = "来自已保存轨迹；未测条件标为未运行；无平滑、无统计误差条。"
        self.node("rect", x=0, y=0, width=1000, height=740, fill="white")
        self.text(28, 33, title, size=22)
        self.text(28, 59, label + " | M1；时间为内部步；原始数据随图保存", size=13, color="#555555")
        self.sources = []

    def node(self, tag, **attributes):
        return ET.SubElement(self.root, tag, {k.replace("_", "-"): str(v) for k, v in attributes.items()})

    def text(self, x, y, value, size=13, color="#222222", anchor="start"):
        element = self.node("text", x=x, y=y, font_size=size, fill=color, text_anchor=anchor,
                            font_family="Microsoft YaHei, Noto Sans CJK SC, Arial, sans-serif")
        element.text = str(value)

    def panel(self, index, title):
        x, y = 28 + (index % 2) * 490, 93 + (index // 2) * 290
        self.text(x, y, title, size=15)
        return x + 46, y + 18, 402, 205

    def missing(self, box):
        x, y, width, height = box
        self.node("rect", x=x, y=y, width=width, height=height, fill="#f2f2f2", stroke="#cccccc")
        self.text(x + width / 2, y + height / 2, "未运行，未填入数值", anchor="middle", color="#555555")

    def axes(self, box, limits, xlabel="全局内部步", ylabel="", yticks=True, xticks=True):
        x, y, width, height = box
        xmin, xmax, ymin, ymax = limits
        yvalues = [] if yticks is False else [ymin + (ymax-ymin)*k/4 for k in range(5)] if yticks is True else yticks
        xvalues = [] if xticks is False else [(xmin + (xmax-xmin)*k/4, f"{xmin+(xmax-xmin)*k/4:g}") for k in range(5)] if xticks is True else xticks
        for value in yvalues:
            yy = y + height - (value-ymin)*height/(ymax-ymin)
            self.node("line", x1=x, x2=x + width, y1=yy, y2=yy, stroke="#eeeeee")
            self.text(x - 7, yy + 4, f"{value:g}", size=11, anchor="end")
        for value, label in xvalues:
            xx = x + (value-xmin)*width/(xmax-xmin)
            self.text(xx, y + height + 17, label, size=11, anchor="middle")
        self.node("line", x1=x, x2=x + width, y1=y + height, y2=y + height, stroke="#777777")
        self.text(x + width / 2, y + height + 37, xlabel, size=12, anchor="middle")
        self.text(x + width, y - 5, ylabel, size=11, anchor="end")

    def line(self, box, limits, steps, values, label, panel, color=None, dashed=False):
        x, y, width, height = box
        xmin, xmax, ymin, ymax = limits
        points = []
        for step, value in zip(steps, values):
            px = x + (float(step) - xmin) * width / (xmax - xmin)
            py = y + height - (float(value) - ymin) * height / (ymax - ymin)
            points.append(f"{px:.3f},{py:.3f}")
            self.sources.append({"panel": panel, "series": label, "step": int(step), "value": float(value)})
        attrs = {"points": " ".join(points), "fill": "none", "stroke": color or COLORS["actual"], "stroke_width": 2}
        if dashed:
            attrs["stroke_dasharray"] = "6 4"
        self.node("polyline", **attrs)

    def raster(self, index, title, group, result, first, last):
        box = self.panel(index, title)
        if result is None:
            self.missing(box)
            return
        roles = ("A", *group.hidden_roles, "O0", "O1")
        x, y, width, height = box
        ticks = list(range(first, last + 1, 3 if last-first <= 20 else 20))
        self.axes(box, (first, last, -0.5, len(roles)-0.5), yticks=False,
                  xticks=[(v,str(v)) for v in ticks])
        for j, role in enumerate(roles):
            yy = y + height - (j + 0.5) * height / len(roles)
            self.text(x - 8, yy + 4, role, size=11, anchor="end")
            self.node("line", x1=x, x2=x+width, y1=yy, y2=yy, stroke="#eeeeee")
            times = result.trace["step"][result.trace["spikes"][:, ROLES[role]].astype(bool)]
            for time in times[(times >= first) & (times <= last)]:
                xx = x + (int(time) - first) * width / (last - first)
                self.node("line", x1=xx, x2=xx, y1=yy-5, y2=yy+5, stroke=COLORS["actual"], stroke_width=2)
                self.sources.append({"panel": index, "series": role, "step": int(time), "value": 1})
        for boundary in range(21, last + 1, 20):
            if boundary >= first:
                xx = x + (boundary-first) * width/(last-first)
                self.node("line", x1=xx, x2=xx, y1=y, y2=y+height, stroke="#777777", stroke_dasharray="3 4")

    def finish(self, directory, stem):
        self.text(28, 724, "灰色竖虚线标记窗口起点；缺测保持空白。图用于机制核验，不表示任务控制表现。", size=12, color="#555555")
        svg = directory / (stem + ".svg")
        ET.ElementTree(self.root).write(svg, encoding="utf-8", xml_declaration=True)
        csv = directory / (stem + "_source.csv")
        write_csv(csv, self.sources)
        return {"svg": svg.name, "source_csv": csv.name, "width_px": 1000, "height_px": 740,
                "svg_sha256": sha256(svg), "source_sha256": sha256(csv),
                "transformations": "No smoothing; fixed panels; native steps; absent conditions are not zero.",
                "uncertainty": "None: deterministic, hand-specified conditions."}


def make_figures(directory, comparisons, load, label):
    directory = Path(directory)
    directory.mkdir()
    indexed = {Group(**c["group"]): c for c in comparisons}

    def result(group, branch):
        comparison = indexed.get(group)
        return None if comparison is None else load(comparison["branches"][branch])

    artifacts = []
    figure = Figure("E0-A 单事件、准备历史与连续响应", label)
    for index, boundary in enumerate(("legacy", "continuous")):
        group = Group("E0.1", "T1", phase=18, boundary=boundary)
        figure.raster(index, "T1 相位18 / " + ("M1-L" if index == 0 else "M1-C"),
                      group, result(group, "A"), 35, 50)
    for index, branch in ((2, "F"), (3, "FS")):
        group = Group("E0.2", "T2", "P", gap=1, order="repeat")
        measured = result(group, branch)
        box = figure.panel(index, "T2 抑制历史 / " + ("一次探测" if branch == "F" else "两次探测，间隔1"))
        if measured is None:
            figure.missing(box)
            continue
        limits = (17, 30, -0.65, 0.85)
        figure.axes(box, limits, ylabel="X 电位", xticks=[(v,str(v)) for v in (17,20,23,26,30)],
                    yticks=[-0.6,0,0.4,0.8])
        steps = np.arange(17, 31)
        figure.line(box, limits, steps, measured.trace["v_pre_threshold"][16:30, ROLES["X"]],
                    "阈值前", index)
        figure.line(box, limits, steps, measured.trace["v_after_reset"][16:30, ROLES["X"]],
                    "复位后", index, COLORS["secondary"], True)
        figure.text(box[0]+4, box[1]+16, "实线：阈值前；虚线：复位后", size=11)
    artifacts.append(figure.finish(directory, "E0_A_single"))

    figure = Figure("E0-B 时间组合：实际计数减去加法预测", label)
    for index, (phase, boundary) in enumerate(( (1,"legacy"), (1,"continuous"), (18,"legacy"), (18,"continuous") )):
        box = figure.panel(index, f"相位 {phase} / {'M1-L' if boundary == 'legacy' else 'M1-C'}")
        x, y, width, height = box
        figure.text(x, y-4, "O1 在100步内的计数差", size=11)
        for row, history in enumerate(("R", "P")):
            figure.text(x-8, y+row*75+33, history, anchor="end")
            for col, gap in enumerate(GAPS):
                group = Group("E0.2", "T2", history, phase, boundary, gap, "repeat")
                joint = result(group, "FS")
                value = None
                if joint is not None:
                    counts = {b: int(result(group,b).trace["spikes"][group.start-1:group.stop,127].sum())
                              for b in group.branches}
                    value = counts["FS"]-counts["F"]-counts["S"]+counts["0"]
                fill = "#eeeeee" if value is None else ("#b5d9d3" if value > 0 else "#ebd2b5" if value < 0 else "white")
                figure.node("rect", x=x+col*79, y=y+row*75, width=75, height=62, fill=fill, stroke="#aaaaaa")
                figure.text(x+col*79+37, y+row*75+36, "未测" if value is None else f"{value:+d}", anchor="middle")
                figure.sources.append({"panel": index,"series": history,"gap": gap,"value": value,"status":"missing" if value is None else "measured"})
        for col, gap in enumerate(GAPS):
            figure.text(x+col*79+37, y+170, gap, anchor="middle")
        figure.text(x+195, y+194, "两次输入的间隔（内部步）", anchor="middle", size=12)
    artifacts.append(figure.finish(directory, "E0_B_temporal"))

    figure = Figure("E0-C 汇合与输入顺序", label)
    for index, motif in enumerate(("T3", "T3-S")):
        group = Group("E0.3", motif, order="simultaneous")
        joint = result(group, "AB")
        box = figure.panel(index, motif + " / M1-L，相位1")
        if joint is None:
            figure.missing(box)
            continue
        figure.axes(box, (-0.3, 3.3, 0, 2.4), xlabel="输出通道与响应类型", ylabel="100步计数",
                    xticks=list(enumerate(("O0 实际","O0 相加","O1 实际","O1 相加"))),yticks=[0,1,2])
        counts = {b: result(group,b).trace["spikes"][group.start-1:group.stop,126:128].sum(0).astype(int)
                  for b in group.branches}
        vals = [counts["AB"][0], (counts["A"]+counts["B"]-counts["0"])[0],
                counts["AB"][1], (counts["A"]+counts["B"]-counts["0"])[1]]
        for j, value in enumerate(vals):
            xx=box[0]+(j+0.3)*box[2]/3.6
            yy=box[1]+box[3]-value*box[3]/2.4
            figure.node("circle", cx=xx, cy=yy, r=5, fill=COLORS["actual"] if j%2==0 else COLORS["additive"])
            figure.text(xx, yy-10, int(value), anchor="middle")
            figure.sources.append({"panel":index,"series":["O0 actual","O0 additive","O1 actual","O1 additive"][j],"value":int(value)})
    for index, boundary in ((2,"legacy"),(3,"continuous")):
        box = figure.panel(index, "T4 顺序 / " + ("M1-L" if boundary=="legacy" else "M1-C") + "，相位1")
        available=any(result(Group("E0.4","T4",gap=d,order=o,boundary=boundary),"AB") is not None
                      for d in GAPS for o in ("AB","BA"))
        if not available:
            figure.missing(box)
            continue
        figure.axes(box, (-0.25, 4.25, -0.1, 1.3), xlabel="两次输入的间隔（内部步）", ylabel="O1 计数",
                    xticks=list(enumerate(str(d) for d in GAPS)),yticks=[0,1])
        for order in ("AB", "BA"):
            for j,gap in enumerate(GAPS):
                group=Group("E0.4","T4",gap=gap,order=order,boundary=boundary)
                measured=result(group,"AB")
                value=None if measured is None else int(measured.trace["spikes"][group.start-1:group.stop,127].sum())
                figure.sources.append({"panel":index,"series":order,"gap":gap,"value":value,"status":"missing" if value is None else "measured"})
                if value is not None:
                    xx=box[0]+(j+0.25)*box[2]/4.5 + (-4 if order=="AB" else 4)
                    yy=box[1]+box[3]-(value+0.1)*box[3]/1.4
                    figure.node("circle" if order=="AB" else "rect", **(
                        {"cx":xx,"cy":yy,"r":4} if order=="AB" else {"x":xx-4,"y":yy-4,"width":8,"height":8}),
                        fill=COLORS["actual"] if order=="AB" else COLORS["additive"])
        figure.text(box[0]+8,box[1]+18,"圆：A先；方：B先；缺测不连线",size=11)
    artifacts.append(figure.finish(directory,"E0_C_spatial_order"))

    figure=Figure("E0-D 循环、输出支路与窗口边界",label)
    for index,(boundary,operation) in enumerate((("legacy","intact"),("continuous","intact"),
                                                 ("continuous","cut_output"),("continuous","sham"))):
        group=Group("E0.loop","T5",boundary=boundary,operation=operation)
        figure.raster(index,f"T5 / {'M1-L' if boundary=='legacy' else 'M1-C'} / {operation}",
                      group,result(group,"A"),21,120)
    artifacts.append(figure.finish(directory,"E0_D_loop"))
    figure=Figure("E0-D 补充：分别断开两条循环边",label)
    for index,(operation,boundary) in enumerate((("cut_forward","legacy"),("cut_forward","continuous"),
                                                 ("cut_return","legacy"),("cut_return","continuous"))):
        group=Group("E0.loop","T5",boundary=boundary,operation=operation)
        figure.raster(index,f"T5 / {'M1-L' if boundary=='legacy' else 'M1-C'} / {operation}",
                      group,result(group,"A"),21,120)
    artifacts.append(figure.finish(directory,"E0_D_loop_cuts"))
    appendix=directory/"appendix"
    appendix.mkdir()
    appendices=[]
    for comparison in comparisons:
        group=Group(**comparison["group"])
        figure=Figure(group.key,label)
        measured={b:load(tid) for b,tid in comparison["branches"].items()}
        joint=group.branches[-1]
        figure.raster(0,"联合/单事件分支发放",group,measured[joint],group.start,group.stop)
        role="X" if "X" in group.hidden_roles else group.hidden_roles[0]
        steps=np.arange(group.start,group.stop+1)
        for index,field in ((1,"v_pre_threshold"),(2,"v_after_reset")):
            box=figure.panel(index,role+(" 阈值前电位" if index==1 else " 复位后电位"))
            series=[r.trace[field][group.start-1:group.stop,ROLES[role]] for r in measured.values()]
            ymin=min(-0.65,min(float(v.min()) for v in series))
            ymax=max(0.85,max(float(v.max()) for v in series))+0.05
            limits=(group.start,group.stop,ymin,ymax)
            figure.axes(box,limits)
            for j,(branch,result_value) in enumerate(measured.items()):
                figure.line(box,limits,steps,result_value.trace[field][group.start-1:group.stop,ROLES[role]],
                            branch,index,("#666666","#365fa0","#ad5700","#00796b")[j],j%2==0)
                figure.text(box[0]+8,box[1]+16+15*j,branch,size=11,
                            color=("#666666","#365fa0","#ad5700","#00796b")[j])
        box=figure.panel(3,"O1 累计发放（分析区间，不是原生窗口计数）")
        maximum=max(int(r.trace["spikes"][group.start-1:group.stop,127].sum()) for r in measured.values())
        limits=(group.start,group.stop,0,max(1,maximum)*1.15)
        figure.axes(box,limits,ylabel="累计次数")
        for j,(branch,result_value) in enumerate(measured.items()):
            values=np.cumsum(result_value.trace["spikes"][group.start-1:group.stop,127])
            figure.line(box,limits,steps,values,branch,3,("#666666","#365fa0","#ad5700","#00796b")[j],j%2==0)
        appendices.append(figure.finish(appendix,group.key))
    write_json(directory/"figure_manifest.json",{"dataset_label":label,"figures":artifacts,
        "appendices":appendices,
        "format":"SVG vector; no external plotting dependency; final journal export not claimed"})
    return artifacts
