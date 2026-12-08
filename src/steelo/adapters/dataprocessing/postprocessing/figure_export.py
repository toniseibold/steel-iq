"""Export analysis plots as PNG previews and vector PDF companions."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure


def save_figure(figure: Figure, path: str | Path, **kwargs) -> None:
    """Keep the requested export and add an embedded-font PDF for PNG figures."""
    path = Path(path)
    figure.savefig(path, **kwargs)
    if path.suffix.lower() == ".png":
        pdf_kwargs = {key: value for key, value in kwargs.items() if key not in {"format", "pil_kwargs", "metadata"}}
        with mpl.rc_context({"pdf.fonttype": 42}):
            figure.savefig(path.with_suffix(".pdf"), **pdf_kwargs)
