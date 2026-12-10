"""
Dolicza results.total_optimized_uplifts do przebiegu, ktory juz jest w bazie.

Po co to istnieje
----------------
Drabina ILP zapisuje wyniki dopiero po domknieciu wszystkich scenariuszy. Jesli
tabela docelowa nie istnieje, zapis pada PO policzeniu calosci — i przy
pieciuset minutach solvera nie ma mowy o powtarzaniu przebiegu z powodu
brakujacej migracji.

Powtarzac nie trzeba, bo zadna z dwoch kolumn nie zalezy od rozwiazania ILP w
sposob, ktorego nie da sie odtworzyc:

  uplift_sum_optimized — to po prostu suma upliftow po blokach, ktore solver
      wybral, a te bloki sa zapisane w results.uplifts_optimization. Odczyt
      jest wiec dokladny, a nie przybliżony: bierzemy to, co solver naprawde
      zwrocil, zamiast liczyc cokolwiek ponownie.

  uplift_sum_random — losowe alokacje zaleza wylacznie od budzetu, kosztow i
      geometrii. Rozwiazanie optymalne nie wchodzi do nich w zaden sposob, wiec
      wystarczy powtorzyc same losowania. To sekundy, nie godziny.

Przy tym samym config.random_seed i tej samej kolejnosci scenariuszy skrypt
odtwarza dokladnie te liczby, ktore policzyl nieudany przebieg.

Zabezpieczenie przed rozjechaniem sie kodu
------------------------------------------
Przygotowanie danych jest tu powtorzone, a nie zaimportowane z optimizer.run(),
bo tamta funkcja liczy wszystko w jednym ciagu. Powtorzony kod moze sie z
czasem rozejsc z oryginalem, dlatego skrypt NIE ufa sobie na slowo: dla kazdego
scenariusza sprawdza, czy suma upliftow policzona z odtworzonej macierzy zgadza
sie z suma odczytana z results.uplifts_optimization. Jesli zbior kandydatow,
ich kolejnosc albo wartosci upliftow byly odtworzone inaczej, te liczby sie nie
zgodza i skrypt przerywa, zamiast zapisac cicho bledny benchmark.

Uruchomienie:
  docker compose --profile ml run --rm ml \
      python src/ml/backfill_total_uplifts.py --config configs/ml/default_run.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.config import PipelineConfig                      # noqa: E402
from src.ml.optimizer import (                                # noqa: E402
    _build_neighborhood,
    _induce_spillover,
    _random_contiguous_selection,
    _uplift_sums,
)
from src.ml.results_writer import _upsert_total_optimized_uplifts  # noqa: E402

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
log = logging.getLogger("backfill")

# Tolerancja porownania sum odtworzonych z zapisanymi. Luzna jak na arytmetyke
# zmiennoprzecinkowa, bo chodzi o wylapanie innego ZBIORU blokow, a nie
# rozniecy na ostatnim bicie.
TOL = 1e-6


def prepare(config, engine):
    """Odtwarza macierz kandydatow dokladnie tak, jak robi to optimizer.run()."""
    uplifts_df      = pd.read_sql("SELECT * FROM results.uplifts", engine)
    models_df       = pd.read_sql("SELECT * FROM results.models",  engine)
    pred_prices_df  = pd.read_sql(
        text("SELECT block_id, costs FROM results.predicted_reg_prices "
             "WHERE model_id = :rf"),
        engine, params={"rf": config.rf_model_id})
    urban_blocks_ng = pd.read_sql("SELECT * FROM core.urban_blocks", engine)
    urban_blocks_gdf = gpd.read_postgis(
        "SELECT block_id, geometry FROM core.urban_blocks_geom",
        engine, geom_col="geometry")

    cf_models = models_df[models_df["model_id"].str.startswith("CF")].copy()
    if config.target_variables:
        cf_models = cf_models[
            cf_models["target_id"].isin(config.target_variables)].copy()

    models_dict = (cf_models.sort_values("run_at")
                   .drop_duplicates("target_id", keep="last")
                   .set_index("model_id")["target_id"].to_dict())
    list_of_models = list(models_dict.keys())
    target_to_model = {t: m for m, t in models_dict.items()}

    sel_for_blocks = uplifts_df[uplifts_df["model_id"].isin(list_of_models)]
    per_model_blocks = {m: set(g["block_id"])
                        for m, g in sel_for_blocks.groupby("model_id")}
    common_blocks = set.intersection(*per_model_blocks.values())
    min_block_ids = sorted(common_blocks)

    post_period = int(cf_models["post_period"].max())
    post_ts = pd.Timestamp(f"{post_period}-01-01")
    ub_post = urban_blocks_ng[
        (urban_blocks_ng["year"] == post_ts) &
        (urban_blocks_ng["block_id"].isin(min_block_ids))].reset_index(drop=True)
    untreated_ids = ub_post[ub_post["treated_all"] == 0]["block_id"].unique().tolist()

    att = pd.read_sql(
        text("SELECT model_id, treatment, verdict FROM results.att_estimates"),
        engine)
    att = att[att["model_id"].isin(list_of_models)]
    passed = att[att["verdict"] == "passes_placebo_test"]
    sign_upl = (passed[["model_id", "treatment"]]
                .rename(columns={"model_id": "model"}).reset_index(drop=True))
    if sign_upl.empty:
        raise RuntimeError("Zadna para nie przeszla placebo — nie ma czego liczyc.")
    log.info("Pary dopuszczone przez placebo: %s",
             [f"{r.model}/{r.treatment}" for r in sign_upl.itertuples()])

    untreated_uplifts = (
        uplifts_df[uplifts_df["block_id"].isin(untreated_ids)]
        .merge(sign_upl, left_on=["model_id", "treatment"],
               right_on=["model", "treatment"], how="inner")
        .drop(columns="model"))
    untreated_uplifts["model_id"] = untreated_uplifts["model_id"].replace(models_dict)

    uplifts_wide = (untreated_uplifts
                    .assign(model_treatment=lambda d: d["model_id"] + "_" + d["treatment"])
                    .pivot(index="block_id", columns="model_treatment", values="uplift")
                    .reset_index())
    uplifts_wide.columns.name = None

    uplifts_for_opt = uplifts_wide.merge(
        pred_prices_df[["block_id", "costs"]], on="block_id", how="left")
    gdf = (urban_blocks_gdf[["block_id", "geometry"]]
           .merge(uplifts_for_opt, on="block_id", how="right")
           .copy().reset_index(drop=True))

    direct_cols = [c for c in gdf.columns if c.endswith("_d1nq")]
    indirect_cols = [c for c in gdf.columns
                     if c.endswith("_1nq") and not c.endswith("_d1nq")]
    U_raw = gdf[direct_cols + indirect_cols].astype(float).fillna(0.0)

    # Kolumny stale sa w optimizer.run() wykluczane z funkcji celu; tutaj
    # odtwarzamy to samo, zeby raportowane pary byly identyczne.
    spread = (U_raw.max() - U_raw.min()).abs()
    flat = spread[spread <= 1e-12].index.tolist()
    if flat:
        log.warning("Kolumny stale, wykluczone jak w pipeline: %s", flat)
        direct_cols = [c for c in direct_cols if c not in flat]
        indirect_cols = [c for c in indirect_cols if c not in flat]
        U_raw = U_raw.drop(columns=flat)

    cost = gdf["costs"].astype(float).values
    log.info("Macierz kandydatow: %d blokow, kolumny bezposrednie=%s, posrednie=%s",
             len(gdf), direct_cols, indirect_cols)

    neigh = _build_neighborhood(gdf, config.proximity_criterion)
    neigh_spill = (neigh if config.spillover_criterion == config.proximity_criterion
                   else _build_neighborhood(gdf, config.spillover_criterion))

    return dict(gdf=gdf, cost=cost, U_raw=U_raw, neigh=neigh,
                neigh_spill=neigh_spill, direct_cols=direct_cols,
                indirect_cols=indirect_cols, target_to_model=target_to_model)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs" / "ml" / "default_run.yaml"))
    ap.add_argument("--dry-run", action="store_true",
                    help="policz i pokaz, ale nie zapisuj do bazy")
    args = ap.parse_args(argv)

    config = PipelineConfig.from_yaml(args.config).optimization
    url = os.environ.get("DATABASE_URL")
    if not url:
        from src.config.env import database_url
        url = database_url()
    engine = create_engine(url)

    summary = pd.read_sql(
        "SELECT optimization_id, cost_limit, objective_function_value "
        "FROM results.optimization_summary ORDER BY optimization_id", engine)
    if summary.empty:
        raise RuntimeError("results.optimization_summary jest pusta — "
                           "najpierw uruchom optymalizacje.")
    log.info("Scenariusze w bazie: %d (%s ... %s)", len(summary),
             summary["optimization_id"].iloc[0], summary["optimization_id"].iloc[-1])

    written = pd.read_sql(
        "SELECT optimization_id, model_id, treatment, block_id, uplift "
        "FROM results.uplifts_optimization", engine)
    recorded = (written.groupby(["optimization_id", "model_id", "treatment"])["uplift"]
                .sum().rename("uplift_sum_optimized").reset_index())
    ring_blocks = {
        (o, m, t): set(g["block_id"])
        for (o, m, t), g in written.groupby(["optimization_id", "model_id", "treatment"])
    }

    prep = prepare(config, engine)
    gdf, U_raw = prep["gdf"], prep["U_raw"]
    block_index = {int(b): i for i, b in enumerate(gdf["block_id"])}

    # ── Kontrola: suma z odtworzonej macierzy musi sie zgadzac z baza ────────
    checked = 0
    for row in recorded.itertuples():
        target = next((t for t, m in prep["target_to_model"].items()
                       if m == row.model_id), None)
        col = f"{target}_{row.treatment}"
        if target is None or col not in U_raw.columns:
            continue
        ids = ring_blocks[(row.optimization_id, row.model_id, row.treatment)]
        rows = [block_index[b] for b in ids if b in block_index]
        if len(rows) != len(ids):
            raise RuntimeError(
                f"{row.optimization_id}: {len(ids) - len(rows)} blokow z bazy nie ma "
                "w odtworzonym zbiorze kandydatow — przygotowanie danych sie rozjechalo.")
        got = float(U_raw[col].values[rows].sum())
        if abs(got - row.uplift_sum_optimized) > TOL:
            raise RuntimeError(
                f"{row.optimization_id}/{row.model_id}/{row.treatment}: suma z "
                f"odtworzonej macierzy {got:.10f} != zapisana "
                f"{row.uplift_sum_optimized:.10f} — nie zapisuje benchmarku.")
        checked += 1
    log.info("Kontrola spojnosci: %d sum zgodnych z results.uplifts_optimization", checked)

    # ── Losowy benchmark, w tej samej kolejnosci i z tym samym ziarnem ───────
    rng = np.random.default_rng(config.random_seed)
    n_draws = int(config.n_random_draws)
    cost = prep["cost"]
    rows_out = []
    for s in summary.itertuples():
        solved = pd.notna(s.objective_function_value)
        totals: dict[tuple[str, str], float] = {}
        if solved:
            for _ in range(n_draws):
                sel = _random_contiguous_selection(
                    rng, cost, prep["neigh"], float(s.cost_limit), config.n_clusters)
                spil = _induce_spillover(sel, prep["neigh_spill"])
                for key, value in _uplift_sums(
                        sel, spil, U_raw, prep["direct_cols"],
                        prep["indirect_cols"]).items():
                    totals[key] = totals.get(key, 0.0) + value

        for col in prep["direct_cols"] + prep["indirect_cols"]:
            treatment = "d1nq" if col.endswith("_d1nq") else "1nq"
            target = col[:-5] if treatment == "d1nq" else col[:-4]
            model_id = prep["target_to_model"][target]
            match = recorded[(recorded.optimization_id == s.optimization_id)
                             & (recorded.model_id == model_id)
                             & (recorded.treatment == treatment)]
            rows_out.append({
                "optimization_id": s.optimization_id,
                "model_id": model_id,
                "treatment": treatment,
                "uplift_sum_optimized": (float(match["uplift_sum_optimized"].iloc[0])
                                         if len(match) else (0.0 if solved else None)),
                "uplift_sum_random": (totals.get((col, treatment), 0.0) / n_draws
                                      if solved else None),
            })

    out = pd.DataFrame(rows_out)
    log.info("Do zapisu: %d wierszy", len(out))
    paired = out.dropna(subset=["uplift_sum_optimized", "uplift_sum_random"])
    for (m, t), g in paired.groupby(["model_id", "treatment"]):
        log.info("  %s/%-4s  optimized=%.4f  random=%.4f  gain=%+.4f (srednie)",
                 m, t, g["uplift_sum_optimized"].mean(),
                 g["uplift_sum_random"].mean(),
                 g["uplift_sum_optimized"].mean() - g["uplift_sum_random"].mean())
    print(out.head(10).to_string(index=False))

    if args.dry_run:
        log.info("--dry-run: nic nie zapisano")
        return 0
    _upsert_total_optimized_uplifts(out, engine)
    log.info("Gotowe.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
