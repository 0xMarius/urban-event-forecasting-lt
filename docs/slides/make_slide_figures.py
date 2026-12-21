"""Draw slide versions of report figures (larger text, English labels, slide aspect ratio).

The report keeps results_local/exog_correlations/nvsc.png; the slides use the figure written
here, built from the same table (results_local/exog_correlations/nvsc.csv).

Usage (from the repository root):  uv run python docs/slides/make_slide_figures.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"

DIAGNOSIS_EN = {
    "Stebėjimas dėl kitų įtariamų ligų ir būklių": "Observation, other suspected diseases",
    "Erkių platinamas virusinis encefalitas, nepatikslintas": "Tick-borne encephalitis, unspecified",
    "Laimo (Lyme) liga": "Lyme disease",
    "Centrinės Europos erkių platinamas encefalitas": "Central European tick-borne encephalitis",
    "Kokliušas, sukeltas Bordetella pertussis": "Whooping cough",
    "Pirminis lytinių organų sifilis": "Primary genital syphilis",
    "Pedikuliozė, sukelta Pediculus humanus capitis": "Head lice",
    "Plaučių tuberkuliozė, patvirtinta nepatikslintais metodais": "Pulmonary tuberculosis",
    "Bakterijų sukeltos intoksikacijos maistu, nepatikslintos": "Bacterial food poisoning",
    "Virusinio hepatito nešiotojas": "Viral hepatitis carrier",
    "Barzdos ir galvos grybelis": "Beard and scalp ringworm",
}
VAR_EN = {
    "oro_temp": "temperature",
    "santyk_oro_dregme": "humidity",
    "kritutliu_kiekis": "precipitation",
    "pm10": "PM10",
    "so2": "SO2",
    "no2": "NO2",
    "o3": "O3",
}
POS, NEG = "#226EA7", "#C8553D"   # deck blue; warm red for negative correlations
INK, MUTED = "#222222", "#666666"


def nvsc_correlations(top_n: int = 8) -> Path:
    table = pl.read_csv(ROOT / "results_local/exog_correlations/nvsc.csv")
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#BBBBBB", "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    panels = [(False, "Raw series"), (True, "Seasonality and trend removed")]
    for ax, (adjusted, title) in zip(axes, panels):
        top = (table.filter(pl.col("adjusted") == adjusted)
               .sort(pl.col("corr").abs(), descending=True).head(top_n))
        labels, values = [], []
        for row in top.iter_rows(named=True):
            name = DIAGNOSIS_EN.get(row["diagnosis"], row["diagnosis"])
            lag = f", lag {row['lag']}"
            labels.append(f"{name}\n{VAR_EN.get(row['var'], row['var'])}{lag}")
            values.append(row["corr"])
        y = range(len(values))
        ax.barh(y, values, color=[POS if v > 0 else NEG for v in values], height=0.62)
        for yi, v in zip(y, values):
            ax.text(v + (0.02 if v > 0 else -0.02), yi, f"{v:+.2f}", va="center",
                    ha="left" if v > 0 else "right", fontsize=10, color=INK)
        ax.set_yticks(list(y))
        ax.set_yticklabels(labels, fontsize=10, linespacing=1.05)
        ax.invert_yaxis()
        ax.axvline(0, color="#888888", linewidth=0.8)
        ax.set_xlim(-1.0, 1.0)
        ax.set_xlabel("Pearson correlation (all shown: q < 0.05)", fontsize=10)
        ax.set_title(title, fontsize=13, loc="left", color=INK, pad=8)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=2.5)
    OUT.mkdir(exist_ok=True)
    out = OUT / "nvsc_correlations.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(nvsc_correlations())
