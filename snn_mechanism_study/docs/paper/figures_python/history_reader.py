"""Reader-oriented alternative to figure 2, from the original paired trajectories."""
import numpy as np
import matplotlib.pyplot as plt
from render import arr, OUT, TEAL, NAVY, GREY

fig, ax = plt.subplots(figsize=(10, 6.4))
fig.subplots_adjust(left=.035, right=.965, bottom=.045, top=.98)
ax.set(xlim=(0, 100), ylim=(0, 100))
ax.axis("off")

def label(x, y, s, size=13, color=NAVY, bold=False, align="left"):
    ax.text(x, y, s, va="center", ha=align, fontsize=size, color=color,
            weight="bold" if bold else "normal")

label(2, 94, "同样多发一个脉冲，小车何时改变施力方向？", 21, bold=True)
label(2, 85, "网络107，两次都删除相同连接，使用相同权值。只换入此前积累的隐藏膜电位。", 12)
label(2, 78, "两次删边后，最先改变的都是16号神经元：它在第3个内部步多发了一次。", 12)
ax.axhline(72, xmin=.02, xmax=.98, color="#BDCBCC", lw=1)
label(2, 65, "施力规则", 13, bold=True)
label(16, 65, "每20个内部步比较一次输出：第二路脉冲更多就向右，否则向左。", 12)
label(47, 53, "本次施力", 15, bold=True, align="center")
label(78, 53, "下一次施力", 15, bold=True, align="center")
for h, name, y in [(0, "历史一", 38), (1, "历史二", 19)]:
    label(2, y+3, name, 15, bold=True)
    label(2, y-3, ["先前连接强度相同","先前连接强度不一"][h], 10, GREY)
    prefix=f"M1_weight_state_cross_20261119_v1/truth/n261300107_w1h{h}d"
    counts=[arr(prefix+f"{d}.npz","closed_counts")[:2] for d in (0,1)]
    acts=[arr(prefix+f"{d}.npz","closed_actions")[:2] for d in (0,1)]
    for d in range(2):
        label(25, y+3.5-7*d, ["不删边","删边后"][d], 11, GREY)
    for t,x in enumerate([39,70]):
        changed=acts[0][t]!=acts[1][t]
        for d in range(2):
            l,r=counts[d][t]
            a=int(r>l)
            assert a==acts[d][t]
            label(x, y+3.5-7*d, f"{l} : {r}", 13)
            label(x+11, y+3.5-7*d, ["向左","向右"][a], 13,
                  TEAL if changed and d else NAVY, bool(changed and d))
    ax.axhline(y-9,xmin=.02,xmax=.98,color="#D7DFDF",lw=.7)
label(2, 4, "读数为“第一路 : 第二路”。历史一当次由左变右；历史二当次仍向右，到下一次才与不删边分支不同。", 10)
for ext in ("png","svg","pdf"):
    fig.savefig(OUT/f"02_history_reader.{ext}",dpi=175)
