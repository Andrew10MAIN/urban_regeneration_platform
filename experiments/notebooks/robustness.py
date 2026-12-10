"""
Rysunki i tabele wrazliwosci wynikow przyczynowych.

Zrodlem jest wylacznie baza: results.att_estimates (efekt, przedzial, werdykt)
i results.placebo_draws (pojedyncze losowania sztucznego leczenia). Dzieki temu
kazdy rysunek w rozdziale o wynikach da sie odtworzyc jednym uruchomieniem
notebooka, bez posredniego pliku, ktory moglby sie rozejsc z baza.

Uzycie:
    from robustness import (load_att, load_placebo_draws, verdict_table,
                            plot_placebo_distributions, plot_att_forest)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Paleta spojna z pozostalymi rysunkami pracy.
C_REAL = "#c0392b"        # efekt oszacowany na danych rzeczywistych
C_PLACEBO = "#8fb8e8"     # rozklad efektow placebo
C_PASS = "#1f4e96"        # para, ktora przeszla bramke
C_FAIL = "#9aa0a6"        # para odrzucona
C_INK = "#0b0b0b"
C_MUTED = "#52514e"
C_GRID = "#e5e5e3"

ESTIMATOR_LABEL = {"causal_forest": "Causal forest", "did": "Difference-in-differences"}
ARM_LABEL = {"d1nq": "Directly treated", "1nq": "Spillover ring"}


def load_att(engine) -> pd.DataFrame:
    """Efekty i werdykty placebo dla wszystkich par model-ramie."""
    df = pd.read_sql(
        "SELECT model_id, target, treatment, att, att_ci_low, att_ci_high, "
        "       placebo_spatial_att_absmax, placebo_spatial_share_significant, "
        "       p_spatial, verdict, verdict_detail, caveat "
        "FROM results.att_estimates ORDER BY target, treatment, model_id",
        engine)
    if df.empty:
        raise RuntimeError("results.att_estimates jest pusta — uruchom studies.")
    df["estimator"] = np.where(df["model_id"].str.startswith("DID"),
                               "did", "causal_forest")
    return df


def load_placebo_draws(engine, placebo_type: str = "spatial") -> pd.DataFrame:
    """Pojedyncze losowania placebo wraz z doklejonym efektem rzeczywistym."""
    df = pd.read_sql(
        "SELECT * FROM results.placebo_draws_report "
        "WHERE placebo_type = %(t)s",
        engine, params={"t": placebo_type})
    if df.empty:
        raise RuntimeError(
            f"Brak losowan placebo typu '{placebo_type}' w results.placebo_draws.")
    return df


def verdict_table(att: pd.DataFrame) -> pd.DataFrame:
    """
    Tabela werdyktow w postaci gotowej do wklejenia do pracy.

    Przedzial sklejony w jeden napis, bo w tabeli czyta sie go jako calosc, a
    nie jako dwie osobne liczby.
    """
    out = pd.DataFrame({
        "Outcome": att["target"],
        "Estimator": att["estimator"].map(ESTIMATOR_LABEL),
        "Treatment": att["treatment"].map(ARM_LABEL),
        "ATT": att["att"].round(3),
        "95% CI": ("[" + att["att_ci_low"].round(3).astype(str) + ", "
                   + att["att_ci_high"].round(3).astype(str) + "]"),
        "Placebo max |ATT|": att["placebo_spatial_att_absmax"].round(3),
        "Placebo significant": (100 * att["placebo_spatial_share_significant"]).round(0),
        "p (spatial)": att["p_spatial"].round(3),
        "Verdict": np.where(att["verdict"] == "passes_placebo_test", "passes", "rejected"),
        "Reason": att["verdict_detail"],
    })
    return out.reset_index(drop=True)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(C_MUTED)
    ax.tick_params(colors=C_MUTED, labelsize=8)
    ax.set_axisbelow(True)


def plot_placebo_distributions(draws: pd.DataFrame, att: pd.DataFrame, *,
                               estimator: str = "causal_forest",
                               bins: int = 18, figsize=(11, 6.4),
                               title=None):
    """
    Rozklad efektow placebo wobec efektu rzeczywistego — panel na kazda pare
    (zmienna wynikowa, ramie leczenia).

    To jest rysunek, ktory uzasadnia werdykt. Histogram pokazuje, co ta sama
    procedura produkuje na sztucznym leczeniu umieszczonym w obszarze
    kontrolnym; pionowa linia to efekt oszacowany na danych rzeczywistych.
    Efekt wiarygodny lezy poza zasiegiem rozkladu placebo — jesli miesci sie w
    nim, nie da sie go odroznic od tego, co metoda znajduje tam, gdzie zadnego
    programu nie bylo.
    """
    import matplotlib.pyplot as plt

    sub = draws[draws["estimator"] == estimator]
    a = att[att["estimator"] == estimator]
    targets = sorted(sub["target_id"].unique())
    arms = ["d1nq", "1nq"]

    fig, axes = plt.subplots(len(targets), len(arms), figsize=figsize,
                             squeeze=False)
    for r, target in enumerate(targets):
        for c, arm in enumerate(arms):
            ax = axes[r][c]
            panel = sub[(sub["target_id"] == target) & (sub["treatment"] == arm)]
            row = a[(a["target"] == target) & (a["treatment"] == arm)]
            if panel.empty or row.empty:
                ax.set_visible(False)
                continue
            row = row.iloc[0]

            ax.hist(panel["att_placebo"].dropna(), bins=bins, color=C_PLACEBO,
                    edgecolor="white", linewidth=0.6, zorder=2,
                    label="placebo draws")
            ax.axvline(row["att"], color=C_REAL, linewidth=2.2, zorder=3,
                       label="estimated effect")

            # Pasmo zasiegu placebo: poza nim efekt uznajemy za wiarygodny.
            absmax = row["placebo_spatial_att_absmax"]
            if np.isfinite(absmax):
                ax.axvspan(-absmax, absmax, color=C_MUTED, alpha=0.08, zorder=1)

            passed = row["verdict"] == "passes_placebo_test"
            ax.set_title(
                f"{target} — {ARM_LABEL[arm]}\n"
                f"ATT = {row['att']:.2f}   p = {row['p_spatial']:.3f}   "
                f"{'PASSES' if passed else 'rejected'}",
                loc="left", fontsize=9,
                color=C_PASS if passed else C_MUTED)
            _style(ax)
            ax.set_yticks([])
            if r == len(targets) - 1:
                ax.set_xlabel("ATT", color=C_MUTED, fontsize=9)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False,
               labelcolor=C_MUTED, fontsize=9, ncol=2,
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(title or f"Spatial placebo test — {ESTIMATOR_LABEL[estimator]}",
                 x=0.01, ha="left", color=C_INK, fontsize=13, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig, axes


def plot_att_forest(att: pd.DataFrame, *, figsize=(9.5, 6.2), title=None):
    """
    Efekty ze wszystkich modeli z przedzialami i progiem placebo.

    Czarny znacznik to najwiekszy co do modulu efekt uzyskany na sztucznym
    leczeniu. Para przechodzi bramke, gdy jej efekt lezy poza tym progiem — a
    nie wtedy, gdy jej wlasny przedzial wyklucza zero. Rozroznienie jest
    istotne, bo przedzial causal forest w tej probie uznaje za istotne takze
    efekty czysto pozorne.
    """
    import matplotlib.pyplot as plt

    df = att.copy()
    df["label"] = (df["target"] + "\n" + df["estimator"].map(ESTIMATOR_LABEL)
                   + " — " + df["treatment"].map(ARM_LABEL))
    df = df.sort_values(["target", "treatment", "estimator"]).reset_index(drop=True)
    y = np.arange(len(df))[::-1]

    fig, ax = plt.subplots(figsize=figsize)
    for i, row in df.iterrows():
        passed = row["verdict"] == "passes_placebo_test"
        color = C_PASS if passed else C_FAIL
        ax.plot([row["att_ci_low"], row["att_ci_high"]], [y[i], y[i]],
                color=color, linewidth=2.2, solid_capstyle="round", zorder=2)
        ax.plot([row["att"]], [y[i]], marker="o", markersize=7, color=color,
                markeredgecolor="white", markeredgewidth=1.0, zorder=3)
        absmax = row["placebo_spatial_att_absmax"]
        if np.isfinite(absmax):
            ax.plot([-absmax, absmax], [y[i], y[i]], linestyle="none",
                    marker="|", markersize=11, color=C_INK, zorder=4)

    ax.axvline(0, color=C_MUTED, linewidth=1.0, linestyle=":", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=8)
    ax.set_xlabel("ATT", color=C_MUTED)
    _style(ax)
    ax.grid(axis="x", color=C_GRID, linewidth=0.8)
    ax.set_title(title or "Estimated effects against the spatial placebo threshold",
                 loc="left", color=C_INK, fontsize=12)

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0], [0], color=C_PASS, linewidth=2.2, marker="o",
               label="passes placebo test"),
        Line2D([0], [0], color=C_FAIL, linewidth=2.2, marker="o",
               label="rejected"),
        Line2D([0], [0], color=C_INK, linestyle="none", marker="|",
               markersize=11, label="placebo max |ATT|"),
    ], frameon=False, labelcolor=C_MUTED, fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig, ax


def placebo_calibration(draws: pd.DataFrame) -> pd.DataFrame:
    """
    Jak czesto kazdy estymator uznaje SZTUCZNE leczenie za istotne.

    Liczba sama w sobie jest wynikiem metodycznym: estymator, ktory znajduje
    istotny efekt tam, gdzie zadnego programu nie bylo, nie moze sluzyc za
    dowod istotnosci na danych rzeczywistych.
    """
    g = (draws.groupby(["estimator", "treatment"])["placebo_significant"]
         .agg(["mean", "count"]).reset_index())
    g["estimator"] = g["estimator"].map(ESTIMATOR_LABEL)
    g["treatment"] = g["treatment"].map(ARM_LABEL)
    g = g.rename(columns={"mean": "share_significant", "count": "draws"})
    g["share_significant"] = (100 * g["share_significant"]).round(1)
    return g
