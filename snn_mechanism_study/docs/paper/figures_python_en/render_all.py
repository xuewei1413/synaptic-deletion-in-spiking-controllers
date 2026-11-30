"""Rebuild the five English plates and the combined review PDF."""
from pathlib import Path
import runpy
from matplotlib.backends.backend_pdf import PdfPages
from figure_style import OUT, plt

with PdfPages(OUT / "Figures_1-5_EN.pdf") as pdf:
    for name in ("controller_plate_v4", "history_plate", "pathway_plate",
                 "prediction_plate", "scores_plate"):
        fig = runpy.run_path(str(OUT / (name + ".py")))["fig"]
        pdf.savefig(fig, facecolor="white")
        plt.close(fig)
