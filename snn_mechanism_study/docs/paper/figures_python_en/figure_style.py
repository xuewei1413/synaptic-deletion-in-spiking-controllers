"""English plates share the Chinese plates' frozen-data loaders and palette."""
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "figures_python"))
from render import GREY, NAVY, RED, TEAL, arr, data, plt

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
