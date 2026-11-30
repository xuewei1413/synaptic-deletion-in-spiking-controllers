"""Two raw-data figures for an internal Chinese research report."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

from snn_mechanism_study.experiments.e2_pair_analysis.figures import Figure, COLORS
from .analyze import save_json

SEEDS = list(range(261022100, 261022104))
RAYS = [("common", -1, "共同−"), ("common", 1, "共同+"),
        ("differential", -1, "差分−"), ("differential", 1, "差分+")]


def annotate(fig, description):
    ET.SubElement(fig.root, "title").text = "E3-A 输出端短时电位操控"
    ET.SubElement(fig.root, "desc").text = description


def mechanism(root, folder):
    baseline = pd.read_csv(root / "baseline_first_window.csv")
    sites = pd.read_csv(root / "unique_target_sites.csv")
    fig = Figure("E3-A：短时电位变化为何几乎没有改变动作", "四个已见母网络、16起点；只分析保存的原始轨迹，无新仿真", height=1280)
    annotate(fig, "第6至20内部步，16个起点的两个输出都每步发放，计数差不再变化。所测320个目标位置有319个本来就会发放。仅两个条件使计数16比16变为17比16，动作均为0。")
    px, py = fig.axes(160, 205, 545, 300, (1, 20, 0, 34), "A  原网输出在窗口内何时发放", "窗口内的内部步", "发放的输出神经元数（共32个）",
                      [(x, str(x)) for x in (1, 5, 10, 15, 20)], [(x, str(x)) for x in (0, 8, 16, 24, 32)])
    counts = baseline.groupby("tick").fired.sum()
    fig.line(px, py, counts.index, counts.values, COLORS[0], 3)
    for x, y in counts.items():
        fig.marker(px(x), py(y), 0, COLORS[0], 4)
    fig.text(px(13), py(26), "第6–20步：32/32均发放", 17, anchor="middle")
    fig.text(160, 626, "每个起点有两个输出；同一位置只计一次。", 17, fill="#52636F")
    fig.text(160, 652, "重复操作的分支不增加独立母网络数量。", 17, fill="#52636F")

    pivots = []
    for key, g in baseline.groupby(["network_seed", "episode_seed", "anchor"]):
        wide = g.pivot(index="tick", columns="channel", values="prefix_count").sort_index()
        pivots.append((key, wide[0] - wide[1]))
    low = min(float(m.min()) for _, m in pivots)
    high = max(float(m.max()) for _, m in pivots)
    lo, hi = min(-1, low - 0.5), max(1, high + 0.5)
    px, py = fig.axes(980, 205, 540, 300, (1, 20, lo, hi), "B  动作计数差在前5步内形成", "窗口内的内部步", "累计计数差 m = n0 − n1",
                      [(x, str(x)) for x in (1, 5, 10, 15, 20)], [(x, str(x)) for x in range(int(np.ceil(lo)), int(np.floor(hi)) + 1)])
    for key, margin in pivots:
        color = COLORS[SEEDS.index(key[0])]
        fig.line(px, py, margin.index, margin.values, color, 1.8)
    for tick in (5, 15):
        fig.element("line", x1=px(tick), x2=px(tick), y1=205, y2=505, stroke="#87949C", stroke_dasharray="5 5")
    for index, seed in enumerate(SEEDS):
        x = 980 + (index % 2) * 260
        y = 625 + (index // 2) * 30
        fig.marker(x + 5, y - 5, index, COLORS[index], 5)
        fig.text(x + 21, y, f"网络{seed % 1000}：4起点", 17)

    values = sites.baseline_pre.to_numpy()
    centers = np.arange(0, 4.201, 0.6)
    histogram, _ = np.histogram(values, np.arange(-0.3, 4.501, 0.6))
    ymax = max(10, int(np.ceil(histogram.max() * 1.2 / 10) * 10))
    px, py = fig.axes(160, 820, 545, 250, (-0.3, 4.5, 0, ymax), "C  注入位置多数远高于发放阈值", "原网阈值前输出电位", "去重后的神经元—内部步数",
                      [(round(x, 1), f"{x:.1f}") for x in centers], [(x, str(int(x))) for x in np.linspace(0, ymax, 5)])
    for center, count in zip(centers, histogram):
        color = COLORS[1] if center < 0.4 else COLORS[0]
        fig.element("rect", x=px(center - 0.20), y=py(count), width=px(center + 0.20)-px(center - 0.20), height=py(0)-py(count), fill=color)
        if count:
            fig.text(px(center), py(count)-9, str(count), 17, anchor="middle")
    for value, color in ((0.4, COLORS[1]), (1.04, COLORS[2])):
        fig.element("line", x1=px(value), x2=px(value), y1=820, y2=1070, stroke=color, stroke_dasharray="5 4", stroke_width=1.8)
    fig.text(160, 1190, "红线：阈值0.4。蓝线：0.4 + 最强单步泄漏后幅度0.64。", 16, fill="#52636F")
    fig.text(160, 1215, "319/320位置原本发放，电位至少1.2；分箱宽度0.6。", 16, fill="#52636F")

    fig.text(980, 782, "D  仅有的计数变化没有改变动作", 23, weight="bold")
    fig.text(980, 820, "网络103，回合3，起点200；单步、a=2", 17)
    columns = [(985, "条件"), (1220, "n0 / n1"), (1370, "m"), (1485, "动作")]
    for x, text in columns:
        fig.text(x, 870, text, 17, weight="bold")
    lines = [("零操作", "16 / 16", "0", "0"), ("第5步，共同+", "17 / 16", "+1", "0"),
             ("第5步，差分+", "17 / 16", "+1", "0"), ("第15步，共同+", "16 / 16", "0", "0")]
    for index, line in enumerate(lines):
        y = 920 + index * 46
        fig.element("line", x1=980, x2=1520, y1=y+16, y2=y+16, stroke="#E0E5E8")
        for (x, _), text in zip(columns, line):
            fig.text(x, y, text, 17)
    fig.text(980, 1155, "第5步的输出0：阈值前电位0 → 0.64，", 17)
    fig.text(980, 1182, "多发放一次。m从0变为+1，均选择动作0。", 17)
    fig.text(980, 1209, "两条件的完整剩余300步均保持。", 17)
    fig.text(70, 1260, "A–C保留16起点的全部数据；D是汇总后定位的稀有响应，不用于证明普遍时间效应。无误差条、无确认性检验。", 16, fill="#52636F")
    fig.save(folder / "output_threshold_and_readout_zh.svg")


def tolerance(root, folder):
    rows = pd.read_csv(root / "all_conditions.csv")
    fig = Figure("E3-A：全部已测条件的响应与功能保留", "1,024个非零条件；每格一个起点×方向×幅度×时点×时长的配对条件", height=1020)
    annotate(fig, "16行代表四网络各四起点，64列代表两相位、两时长、四条正负方向与四档幅度。1022格计数不变，2格计数改变；全部动作与控制表现不变。该图未定位行为容许边界。")
    left, top, cellw, cellh, gap = 300, 240, 18, 30, 15
    groups = [(5, 1), (5, 5), (15, 1), (15, 5)]
    anchors = list(rows[["network_seed", "episode_seed", "anchor"]].drop_duplicates().sort_values(["network_seed", "episode_seed", "anchor"]).itertuples(index=False, name=None))
    lookup = {tuple(row[k] for k in ("network_seed", "episode_seed", "anchor", "phase", "length", "direction", "sign", "amplitude")): row.state
              for _, row in rows.iterrows()}
    palette = {"0": "#F0F2F3", "C": "#007D78", "A": "#4266A8", "L": "#A77316", "F": "#C14F37"}
    for gi, (phase, length) in enumerate(groups):
        gx = left + gi * (16 * cellw + gap)
        fig.text(gx + 8*cellw, 149, f"第{phase}步开始 · {length}步操作", 19, anchor="middle", weight="bold")
        for ri, (_, _, label) in enumerate(RAYS):
            fig.text(gx + (4*ri+2)*cellw, 187, label, 16, anchor="middle")
            for ai, a in enumerate((0.1, 0.4, 1, 2)):
                label = {0.1: ".1", 0.4: ".4", 1: "1", 2: "2"}[a]
                fig.text(gx + (4*ri+ai+0.5)*cellw, 219, label, 12, anchor="middle")
    for index, (network, episode, anchor) in enumerate(anchors):
        y = top + index * cellh
        label = f"网{network % 1000}  回合{episode % 1000}  起点{anchor}"
        fig.text(70, y + 21, label, 16)
        for gi, (phase, length) in enumerate(groups):
            gx = left + gi * (16 * cellw + gap)
            for ri, (direction, sign, _) in enumerate(RAYS):
                for ai, a in enumerate((0.1, 0.4, 1.0, 2.0)):
                    state = lookup[(network, episode, anchor, phase, length, direction, sign, a)]
                    x = gx + (4*ri+ai)*cellw
                    fig.element("rect", x=x, y=y, width=cellw-1, height=cellh-1, fill=palette[state])
                    fig.text(x+cellw/2, y+20, state, 12, anchor="middle", fill="white" if state != "0" else "#52636F")
        if index % 4 == 3:
            fig.element("line", x1=65, x2=1505, y1=y+cellh+1, y2=y+cellh+1, stroke="#7C8B94", stroke_width=1.2)
    fig.element("rect", x=70, y=775, width=24, height=24, fill=palette["0"])
    fig.text(110, 795, "0：六窗口计数不变，完整闭环动作不变（1,022条件）", 20)
    fig.element("rect", x=70, y=820, width=24, height=24, fill=palette["C"])
    fig.text(110, 840, "C：计数改变，完整闭环动作不变（2条件）", 20)
    fig.text(70, 887, "所有条件均完成前100步及原回合剩余部分；四档均通过，共256条四点曲线。", 20, weight="bold")
    fig.text(70, 930, "各方向的四列依次为a=0.1、0.4、1、2。五步操作每步幅度是单步的1/√5，总平方预算相同。", 17, fill="#52636F")
    fig.text(70, 964, "本图只显示实际测试点。由于没有动作分歧，尚未测得行为失败边界，不能据此比较工作区大小。", 17, fill="#52636F")
    fig.save(folder / "conditional_tolerance_grid_zh.svg")


def main(root, folder_name="figures_v2"):
    folder = root / folder_name
    folder.mkdir()
    mechanism(root, folder)
    tolerance(root, folder)
    save_json(folder / "figure_provenance.json", {"destination": "internal Chinese research report, not journal submission",
              "source_tables": ["all_conditions.csv", "baseline_first_window.csv", "unique_target_sites.csv", "changed_spike_details.csv"],
              "uncertainty": "none; descriptive deterministic repeated conditions on 4 mother networks",
              "smoothing": "none", "histogram_edges": list(np.arange(-0.3, 4.501, 0.6)),
              "imputed_conditions": 0, "grid_cells": 1024,
              "skill_citation": "Kassis et al. (2026). https://doi.org/10.48550/arXiv.2609.00065"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory.resolve())
