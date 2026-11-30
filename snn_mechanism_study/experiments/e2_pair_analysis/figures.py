"""Data-preserving SVG figures; raster export uses the bundled Sharp renderer."""

import argparse
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .analyze import PROJECT, read_json, save_json, sha

COLORS = ["#007D78", "#C14F37", "#4266A8", "#8A6111"]
SEEDS = list(range(261022100, 261022104))


class Figure:
    def __init__(self, title, subtitle, height=1280):
        self.root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1600", height=str(height), viewBox=f"0 0 1600 {height}")
        ET.SubElement(self.root, "style").text = "text{font-family:'Microsoft YaHei','Arial',sans-serif;fill:#26333D}"
        self.element("rect", x=0, y=0, width=1600, height=height, fill="white")
        self.text(70, 47, title, 30, weight="bold")
        self.text(70, 83, subtitle, 18, fill="#52636F")

    def element(self, tag, **attrs):
        return ET.SubElement(self.root, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(self, x, y, value, size=18, anchor="start", weight="normal", **attrs):
        item = self.element("text", x=x, y=y, font_size=size, text_anchor=anchor, font_weight=weight, **attrs)
        lines = str(value).split("\n")
        for i, line in enumerate(lines):
            ET.SubElement(item, "tspan", x=str(x), dy="0" if i == 0 else str(size + 4)).text = line

    def marker(self, x, y, index, color, radius=4, opacity=1):
        attrs = {"fill": color, "fill_opacity": opacity, "stroke": color, "stroke_opacity": opacity}
        if index == 0:
            self.element("circle", cx=x, cy=y, r=radius, **attrs)
        elif index == 1:
            self.element("rect", x=x-radius, y=y-radius, width=2*radius, height=2*radius, **attrs)
        elif index == 2:
            self.element("polygon", points=f"{x},{y-radius*1.2} {x-radius},{y+radius} {x+radius},{y+radius}", **attrs)
        else:
            self.element("polygon", points=f"{x},{y-radius*1.3} {x-radius},{y} {x},{y+radius*1.3} {x+radius},{y}", **attrs)

    def axes(self, x, y, w, h, bounds, title, xlabel, ylabel, xticks, yticks):
        xmin, xmax, ymin, ymax = bounds
        px = lambda value: x + (value-xmin)/(xmax-xmin)*w
        py = lambda value: y+h-(value-ymin)/(ymax-ymin)*h
        self.text(x, y-38, title, 23, weight="bold")
        for value, label in yticks:
            self.element("line", x1=x, y1=py(value), x2=x+w, y2=py(value), stroke="#E0E5E8", stroke_width=1)
            self.text(x-13, py(value)+6, label, 17, anchor="end")
        for value, label in xticks:
            self.element("line", x1=px(value), y1=y+h, x2=px(value), y2=y+h+5, stroke="#73828C")
            self.text(px(value), y+h+27, label, 17, anchor="middle")
        self.element("line", x1=x, y1=y, x2=x, y2=y+h, stroke="#73828C", stroke_width=1.3)
        self.element("line", x1=x, y1=y+h, x2=x+w, y2=y+h, stroke="#73828C", stroke_width=1.3)
        if ymin < 0 < ymax:
            self.element("line", x1=x, y1=py(0), x2=x+w, y2=py(0), stroke="#9DAAB2", stroke_width=1.3)
        self.text(x+w/2, y+h+78, xlabel, 19, anchor="middle")
        self.text(x-78, y+h/2, ylabel, 19, anchor="middle", transform=f"rotate(-90 {x-78} {y+h/2})")
        return px, py

    def line(self, px, py, xs, ys, color, width=2, dash=None):
        points = " ".join(f"{px(float(x)):.3f},{py(float(y)):.3f}" for x, y in zip(xs, ys) if np.isfinite(x) and np.isfinite(y))
        attrs = {"points": points, "fill": "none", "stroke": color, "stroke_width": width}
        if dash:
            attrs["stroke_dasharray"] = dash
        self.element("polyline", **attrs)

    def save(self, path):
        if path.exists():
            raise FileExistsError(path)
        ET.indent(self.root)
        ET.ElementTree(self.root).write(path, encoding="utf-8", xml_declaration=True)


def overview(root, rows, output):
    fig = Figure("结构干扰后的活动、读出与控制表现", "四个母网络，1,600 个配对条件；固定输入探测为六窗口，行为损失比较前100步")
    for i, seed in enumerate(SEEDS):
        fig.marker(230+i*300, 121, i, COLORS[i], 6)
        fig.text(247+i*300, 128, f"网络{seed % 1000}", 19)
    xy = [(165, 215, 555, 335), (985, 215, 525, 335), (165, 785, 555, 315), (985, 785, 525, 315)]
    px, py = fig.axes(*xy[0], (0, 21, -1, 27), "A  各网络的剂量结果", "名义删除比例（%）", "前100步平均少完成的步数", [(v, str(v)) for v in (1, 5, 10, 20)], [(v, str(v)) for v in (0, 5, 10, 15, 20, 25)])
    for i, seed in enumerate(SEEDS):
        group = rows[rows.network_seed == seed].groupby("nominal_fraction").d100.mean()
        xs, ys = group.index.to_numpy()*100, group.to_numpy()*100
        fig.line(px, py, xs, ys, COLORS[i], 2.5)
        for a, b in zip(xs, ys):
            fig.marker(px(a), py(b), i, COLORS[i], 6)
    xmax = math.ceil(rows.hidden_voltage_post_mean.max()*1.03)
    px, py = fig.axes(*xy[1], (0, xmax, -3, 95), "B  隐层变化与任务损失", "隐层电位差：逐步RMS / 阈值", "前100步少完成的步数", [(v, str(v)) for v in np.linspace(0, xmax, 5)], [(v, str(v)) for v in (0, 25, 50, 75)])
    for i, seed in enumerate(SEEDS):
        group = rows[rows.network_seed == seed]
        for a, b in zip(group.hidden_voltage_post_mean, group.d100*100):
            fig.marker(px(a), py(b), i, COLORS[i], 3.1, 0.42)
    xmax = max(1, math.ceil(rows.output_count_abs_delta_common_mean.max()*1.04))
    px, py = fig.axes(*xy[2], (0, xmax, -3, 95), "C  输出计数变化与任务损失", "两输出计数绝对差的均值", "前100步少完成的步数", [(v, str(v)) for v in np.linspace(0, xmax, 5)], [(v, str(v)) for v in (0, 25, 50, 75)])
    for i, seed in enumerate(SEEDS):
        group = rows[rows.network_seed == seed]
        for a, b in zip(group.output_count_abs_delta_common_mean, group.d100*100):
            fig.marker(px(a), py(b), i, COLORS[i], 3.1, 0.42)
    order = ["windows_1_to_6", "windows_7_to_100", "after_window_100", "not_observed_before_endpoint"]
    labels = ["1–6", "7–100", "100之后", "未观察到"]
    px, py = fig.axes(*xy[3], (-0.5, 3.5, -3, 95), "D  动作改变出现的时段", "首次动作分歧的相对窗口", "前100步少完成的步数", list(enumerate(labels)), [(v, str(v)) for v in (0, 25, 50, 75)])
    rng = np.random.RandomState(261023610)
    for j, category in enumerate(order):
        group = rows[rows.closed_action_timing == category]
        fig.text(px(j), xy[3][1]-12, f"n={len(group)}", 17, anchor="middle")
        for row in group.itertuples(index=False):
            index = SEEDS.index(row.network_seed)
            fig.marker(px(j+rng.uniform(-0.20, 0.20)), py(row.d100*100), index, COLORS[index], 3, 0.4)
    fig.text(70, 1260, "A 每点均值含100个重复条件。B–D 保留全部条件；重叠点未删去。D 仅类别内横向抖动，纵轴原值不变。", 17, fill="#52636F")
    fig.save(output / "activity_readout_damage_zh.svg")


def case_figure(root, rows, output):
    summary = read_json(root / "summary.json")
    example = summary["matched_inverse_example"]
    if example is None:
        return
    manifest = read_json(root / "manifest.json")
    source = PROJECT / manifest["source_run"]
    state = read_json(source / "progress.json")
    audit = read_json(source / state["audit"] / "audit.json")
    unit_map = {Path(p).parts[1]: source/p for p in audit["completed_units_sha256"] if p.startswith("branches/")}
    left, right = example["left"], example["right"]
    curves = []
    for row in (left, right):
        unit = unit_map[row["id_fixed"]]
        marker = read_json(unit / "completion.json")
        if sha(unit / "paired_curves.npz") != marker["files"]["paired_curves.npz"]:
            raise ValueError("Case curves changed")
        with np.load(unit / "paired_curves.npz", allow_pickle=False) as saved:
            fixed = {k: saved[k].copy() for k in saved.files}
        unit = unit_map[row["id_closed"]]
        marker = read_json(unit / "completion.json")
        if sha(unit / "paired_curves.npz") != marker["files"]["paired_curves.npz"]:
            raise ValueError("Case curves changed")
        with np.load(unit / "paired_curves.npz", allow_pickle=False) as saved:
            closed = {k: saved[k].copy() for k in saved.files}
        curves.append((fixed, closed))
    colors = [COLORS[0], COLORS[1]]
    fig = Figure("同剂量、同起点：隐层变化更大，不一定损失更多", "网络101，回合261026002，起点20；两个边集都删除297/1485条HH边；按原定逆序示例规则选取")
    for i, row in enumerate((left, right)):
        fig.element("line", x1=215+i*610, y1=122, x2=250+i*610, y2=122, stroke=colors[i], stroke_width=3)
        fig.text(260+i*610, 129, f"边集{row['variant_id'].split('_')[-1]}：前100步少完成{row['d100']*100:.0f}步", 20)
    a, b, c, d = (165, 215, 555, 335), (985, 215, 525, 335), (165, 785, 555, 315), (985, 785, 525, 315)
    maximum = max(float(curve[0]["hidden_voltage_post_rms_threshold_units"].max()) for curve in curves)
    ymax = math.ceil(maximum)
    px, py = fig.axes(*a, (1, 120, 0, ymax), "A  同输入下的隐层电位差", "相对内部步", "RMS电位差 / 阈值", [(v, str(v)) for v in (1, 20, 40, 60, 80, 100, 120)], [(v, str(round(v, 1))) for v in np.linspace(0, ymax, 5)])
    for color, curve in zip(colors, curves):
        fig.line(px, py, np.arange(1, 121), curve[0]["hidden_voltage_post_rms_threshold_units"], color, 2.1)
    px, py = fig.axes(*b, (1, 6, -6, 2), "B  同输入下的输出计数差 m", "相对窗口", "m = count0 − count1", [(v, str(v)) for v in range(1, 7)], [(v, str(v)) for v in (-6, -4, -2, 0, 2)])
    baseline = curves[0][0]["baseline_output_counts"]
    fig.line(px, py, np.arange(1, 7), baseline[:, 0]-baseline[:, 1], "#56646D", 1.7, "6 4")
    for color, curve in zip(colors, curves):
        values = curve[0]["output_margin_count0_minus_count1"]
        fig.line(px, py, np.arange(1, 7), values, color, 2.3)
        for x, y in enumerate(values, 1):
            fig.marker(px(x), py(y), 0, color, 4)
    px, py = fig.axes(*c, (1, 100, -6, 2), "C  自主闭环中的输出计数差", "干扰后的环境步", "m = count0 − count1", [(v, str(v)) for v in (1, 20, 40, 60, 80, 100)], [(v, str(v)) for v in (-6, -4, -2, 0, 2)])
    baseline = curves[0][1]["baseline_output_counts"][:100]
    fig.line(px, py, np.arange(1, len(baseline)+1), baseline[:, 0]-baseline[:, 1], "#56646D", 1.5, "6 4")
    for color, curve in zip(colors, curves):
        values = curve[1]["output_margin_count0_minus_count1"][:100]
        fig.line(px, py, np.arange(1, len(values)+1), values, color, 1.8)
    px, py = fig.axes(*d, (1, 100, -2, 95), "D  前100步内累积少完成的步数", "干扰后的环境步", "累积奖励损失（步）", [(v, str(v)) for v in (1, 20, 40, 60, 80, 100)], [(v, str(v)) for v in (0, 25, 50, 75)])
    for color, row, curve in zip(colors, (left, right), curves):
        horizon = np.arange(1, 101)
        n0, n = len(curve[1]["baseline_output_counts"]), len(curve[1]["output_counts"])
        shortfall = np.minimum(horizon, n0)-np.minimum(horizon, n)
        fig.line(px, py, horizon, shortfall, color, 2.5)
    fig.text(70, 1260, "灰虚线为零删除。m≥0选动作0，m<0选动作1。r1前100步无损失，但随后第289步失败，比基线少存活191步。", 17, fill="#52636F")
    fig.save(output / "matched_example_zh.svg")


def main(root):
    rows = pd.read_csv(root / "paired_analysis_rows.csv")
    output = root / "figures"
    output.mkdir(exist_ok=True)
    overview(root, rows, output)
    case_figure(root, rows, output)
    (output / "interpretation_sources").mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), output / "interpretation_sources" / Path(__file__).name)
    save_json(output / "figure_metadata.json", {"purpose": "internal scientific analysis, not journal-format certification",
        "engine": "native SVG because the available bundled Python does not include Matplotlib",
        "font": "Microsoft YaHei, installed locally", "width_pixels": 1600, "height_pixels": 1280,
        "source_table_sha256": sha(root / "paired_analysis_rows.csv"), "source_code_sha256": sha(Path(__file__)),
        "raw_points_retained": 1600, "pvalues_or_confidence_intervals_shown": False,
        "timing_category_jitter_seed": 261023610, "timing_category_jitter_x_only": True,
        "example_selection": read_json(root / "summary.json")["matched_inverse_example"]["rule"],
        "alt_text_overview": "四个母网络的剂量均值及全部配对点，展示隐层和输出变化与任务损失的不同关系，以及动作分歧出现时段。",
        "alt_text_example": "同网络同剂量同起点两个边集，隐层变化较大者前100步损失较小，但它在更晚时段仍有损伤。"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
