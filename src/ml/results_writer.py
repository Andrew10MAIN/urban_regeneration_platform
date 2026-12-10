"""
Persist ML results to the results.* tables in urban_db.

Tables written by save_results() (per CF model):
  results.models           — df_model     (ON CONFLICT DO UPDATE)
  results.hyperparameters  — hyper_df     (ON CONFLICT DO UPDATE)
  results.features         — features_df  (ON CONFLICT DO UPDATE)
  results.uplifts          — uplift_long  (ON CONFLICT DO UPDATE)

Tables written by save_optimization():
  results.uplifts_optimization       — uplifts_final  (ON CONFLICT DO UPDATE)
  results.optimization_summary       — summary        (ON CONFLICT DO UPDATE)
  results.optimization_weights_setup — weights_df     (ON CONFLICT DO UPDATE)
  results.total_optimized_uplifts    — totals_df      (ON CONFLICT DO UPDATE)

A budget sweep writes one summary row and one weights block per scenario, so
these three tables hold many optimization_ids at a time. Pass purge=True to
clear them before writing a fresh sweep.
"""

from __future__ import annotations

import logging
import pandas as pd
from sqlalchemy.engine import Engine
from sqlalchemy import bindparam, text

log = logging.getLogger(__name__)

BATCH = 500


# ── CF model results ────────────────────────────────────────────────────────────

def _upsert_models(df: pd.DataFrame, engine: Engine) -> int:
    rows = df.to_dict(orient="records")
    sql = text("""
        INSERT INTO results.models
            (model_id, model_type, random_seed, target_id, pre_period, post_period, run_at)
        VALUES
            (:model_id, :model_type, :random_seed, :target_id, :pre_period, :post_period, :run_at)
        ON CONFLICT (model_id) DO UPDATE SET
            model_type  = EXCLUDED.model_type,
            random_seed = EXCLUDED.random_seed,
            target_id   = EXCLUDED.target_id,
            pre_period  = EXCLUDED.pre_period,
            post_period = EXCLUDED.post_period,
            run_at      = EXCLUDED.run_at
    """)
    with engine.begin() as conn:
        conn.execute(sql, rows)
    log.info("results.models: upserted %d row(s)", len(rows))
    return len(rows)


def _upsert_hyperparameters(df: pd.DataFrame, engine: Engine) -> int:
    rows = df.to_dict(orient="records")
    sql = text("""
        INSERT INTO results.hyperparameters (model_id, hyper_parameter, value)
        VALUES (:model_id, :hyper_parameter, :value)
        ON CONFLICT (model_id, hyper_parameter) DO UPDATE SET
            value = EXCLUDED.value
    """)
    with engine.begin() as conn:
        conn.execute(sql, rows)
    log.info("results.hyperparameters: upserted %d row(s)", len(rows))
    return len(rows)


def _upsert_features(df: pd.DataFrame, engine: Engine) -> int:
    rows = df.to_dict(orient="records")
    sql = text("""
        INSERT INTO results.features (model_id, feature_no, var_id, year)
        VALUES (:model_id, :feature_no, :var_id, :year)
        ON CONFLICT (model_id, feature_no) DO UPDATE SET
            var_id = EXCLUDED.var_id,
            year   = EXCLUDED.year
    """)
    with engine.begin() as conn:
        conn.execute(sql, rows)
    log.info("results.features: upserted %d row(s)", len(rows))
    return len(rows)


def _upsert_uplifts(df: pd.DataFrame, engine: Engine) -> int:
    """
    Replace the uplifts of each model present in df.

    Rows are deleted per model_id first, because a model_id may be re-pointed
    at a different target variable between runs. A plain upsert would then
    leave uplifts of the previous target behind for any block the new model
    does not cover, silently mixing two causal structures in one model_id.
    """
    rows = df.to_dict(orient="records")
    model_ids = sorted(df["model_id"].unique().tolist())
    sql = text("""
        INSERT INTO results.uplifts (block_id, model_id, treatment, uplift)
        VALUES (:block_id, :model_id, :treatment, :uplift)
        ON CONFLICT (block_id, model_id, treatment) DO UPDATE SET
            uplift = EXCLUDED.uplift
    """)
    total = 0
    with engine.begin() as conn:
        delete_sql = text(
            "DELETE FROM results.uplifts WHERE model_id IN :model_ids"
        ).bindparams(bindparam("model_ids", expanding=True))
        deleted = conn.execute(delete_sql, {"model_ids": model_ids}).rowcount
        for i in range(0, len(rows), BATCH):
            conn.execute(sql, rows[i : i + BATCH])
            total += len(rows[i : i + BATCH])
    log.info(
        "results.uplifts: deleted %d stale row(s) for %s, inserted %d row(s)",
        deleted or 0, model_ids, total,
    )
    return total


def save_results(result, engine: Engine) -> dict[str, int]:
    """Persist a single CF model run to the database."""
    log.info("Saving CF model results [%s]...", result.df_model["model_id"].iloc[0])
    return {
        "results.models":          _upsert_models(result.df_model, engine),
        "results.hyperparameters": _upsert_hyperparameters(result.hyper_df, engine),
        "results.features":        _upsert_features(result.features_df, engine),
        "results.uplifts":         _upsert_uplifts(result.uplift_long, engine),
    }


# ── Optimization results ────────────────────────────────────────────────────────

def _upsert_uplifts_optimization(df: pd.DataFrame, engine: Engine) -> int:
    """
    Uplifty wchodzace do funkcji celu, per scenariusz.

    Wiersze kazdego zapisywanego optimization_id sa najpierw USUWANE, a nie
    tylko nadpisywane. Rozwiazanie scenariusza to jeden zbior blokow i tabela
    ma go odwzorowywac, a nie akumulowac. Przy samym ON CONFLICT DO UPDATE
    kazdy blok, ktory kiedykolwiek pojawil sie pod tym identyfikatorem,
    zostawal w bazie na zawsze — a wtedy suma upliftow przestaje odpowiadac
    funkcji celu. Dokladnie to wyszlo w przebiegu z 2026-12-09: trzy scenariusze
    z 51 mialy w bazie zbior bedacy suma dwoch roznych rozwiazan, przy
    poprawnej i spojnej wartosci funkcji celu.
    """
    rows = df.to_dict(orient="records")
    opt_ids = sorted(df["optimization_id"].unique().tolist())
    sql = text("""
        INSERT INTO results.uplifts_optimization
            (optimization_id, model_id, block_id, treatment, uplift)
        VALUES
            (:optimization_id, :model_id, :block_id, :treatment, :uplift)
        ON CONFLICT (optimization_id, model_id, block_id, treatment) DO UPDATE SET
            uplift = EXCLUDED.uplift
    """)
    total = 0
    with engine.begin() as conn:
        deleted = conn.execute(
            text("DELETE FROM results.uplifts_optimization "
                 "WHERE optimization_id IN :ids")
            .bindparams(bindparam("ids", expanding=True)),
            {"ids": opt_ids},
        ).rowcount or 0
        for i in range(0, len(rows), BATCH):
            conn.execute(sql, rows[i : i + BATCH])
            total += len(rows[i : i + BATCH])
    log.info("results.uplifts_optimization: usunieto %d starych wierszy, "
             "zapisano %d dla %d scenariuszy", deleted, total, len(opt_ids))
    return total


def _upsert_optimization_summary(df: pd.DataFrame, engine: Engine) -> int:
    rows = df.to_dict(orient="records")
    sql = text("""
        INSERT INTO results.optimization_summary
            (optimization_id, cost_used, cost_limit, objective_function_value,
             solver_status, solution_status, proximity_criterion,
             spillover_criterion, treatment_spillovers, clusters_number,
             time_limit, run_at)
        VALUES
            (:optimization_id, :cost_used, :cost_limit, :objective_function_value,
             :solver_status, :solution_status, :proximity_criterion,
             :spillover_criterion, :treatment_spillovers, :clusters_number,
             :time_limit, :run_at)
        ON CONFLICT (optimization_id) DO UPDATE SET
            cost_used                = EXCLUDED.cost_used,
            cost_limit               = EXCLUDED.cost_limit,
            objective_function_value = EXCLUDED.objective_function_value,
            solver_status            = EXCLUDED.solver_status,
            solution_status          = EXCLUDED.solution_status,
            proximity_criterion      = EXCLUDED.proximity_criterion,
            spillover_criterion      = EXCLUDED.spillover_criterion,
            treatment_spillovers     = EXCLUDED.treatment_spillovers,
            clusters_number          = EXCLUDED.clusters_number,
            time_limit               = EXCLUDED.time_limit,
            run_at                   = EXCLUDED.run_at
    """)
    with engine.begin() as conn:
        conn.execute(sql, rows)
    log.info("results.optimization_summary: upserted %d row(s)", len(rows))
    return len(rows)


def _upsert_optimization_weights(df: pd.DataFrame, engine: Engine) -> int:
    rows = df.to_dict(orient="records")
    sql = text("""
        INSERT INTO results.optimization_weights_setup
            (optimization_id, model_id, uplift, uplift_weight)
        VALUES
            (:optimization_id, :model_id, :uplift, :uplift_weight)
        ON CONFLICT (optimization_id, model_id, uplift) DO UPDATE SET
            uplift_weight = EXCLUDED.uplift_weight
    """)
    total = 0
    with engine.begin() as conn:
        for i in range(0, len(rows), BATCH):
            conn.execute(sql, rows[i : i + BATCH])
            total += len(rows[i : i + BATCH])
    log.info("results.optimization_weights_setup: upserted %d row(s)", total)
    return total


def _upsert_total_optimized_uplifts(df: pd.DataFrame, engine: Engine) -> int:
    """
    Per-scenario uplift totals: the optimised allocation and the mean of the
    random allocations of the same budget.

    Written after the summary, because the table references
    results.optimization_summary(optimization_id).
    """
    if df.empty:
        log.info("results.total_optimized_uplifts: nothing to write")
        return 0
    rows = df.where(pd.notna(df), None).to_dict(orient="records")
    sql = text("""
        INSERT INTO results.total_optimized_uplifts
            (optimization_id, model_id, treatment,
             uplift_sum_optimized, uplift_sum_random)
        VALUES
            (:optimization_id, :model_id, :treatment,
             :uplift_sum_optimized, :uplift_sum_random)
        ON CONFLICT (optimization_id, model_id, treatment) DO UPDATE SET
            uplift_sum_optimized = EXCLUDED.uplift_sum_optimized,
            uplift_sum_random    = EXCLUDED.uplift_sum_random
    """)
    total = 0
    with engine.begin() as conn:
        for i in range(0, len(rows), BATCH):
            conn.execute(sql, rows[i : i + BATCH])
            total += len(rows[i : i + BATCH])
    log.info("results.total_optimized_uplifts: upserted %d row(s)", total)
    return total


OPTIMIZATION_TABLES = (
    "results.optimization_summary",
    "results.optimization_weights_setup",
    "results.uplifts_optimization",
    "results.total_optimized_uplifts",
    "results.optimization_selection",
)


def _upsert_optimization_selection(df: pd.DataFrame, engine: Engine) -> int:
    """
    Wybrane kwartaly — sama decyzja optymalizatora, bez wzgledu na to, jakie
    efekty wolno jej bylo przypisac.

    Wiersze danego optimization_id sa najpierw usuwane. Rozwiazanie dla
    scenariusza jest jednym zbiorem blokow, a nie zbiorem narastajacym: przy
    zwyklym upsercie powtorzony przebieg, ktory wybral mniej kwartalow,
    zostawilby po poprzednim resztki i w bazie powstalaby suma dwoch roznych
    rozwiazan. Tak wlasnie wygladaly skutki bledu z 2026-12-09.
    """
    if df is None or df.empty:
        log.info("results.optimization_selection: nic do zapisu")
        return 0
    rows = df.to_dict(orient="records")
    opt_ids = sorted(df["optimization_id"].unique().tolist())
    sql = text("""
        INSERT INTO results.optimization_selection
            (optimization_id, block_id, role)
        VALUES (:optimization_id, :block_id, :role)
        ON CONFLICT (optimization_id, block_id, role) DO NOTHING
    """)
    total = 0
    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM results.optimization_selection "
                 "WHERE optimization_id IN :ids")
            .bindparams(bindparam("ids", expanding=True)),
            {"ids": opt_ids},
        )
        for i in range(0, len(rows), BATCH):
            conn.execute(sql, rows[i : i + BATCH])
            total += len(rows[i : i + BATCH])
    log.info("results.optimization_selection: zapisano %d wierszy dla %d scenariuszy",
             total, len(opt_ids))
    return total


def check_optimization_tables(engine: Engine) -> None:
    """
    Sprawdza, ze wszystkie tabele docelowe istnieja — PRZED uruchomieniem
    solvera, nie po.

    Drabina zapisuje wyniki dopiero po domknieciu wszystkich scenariuszy, wiec
    brakujaca migracja ujawniala sie po kilku godzinach pracy CBC, gdy
    obliczenia byly juz zrobione, a czesc tabel zapisana. To samo sprawdzenie
    kosztuje tu jedno zapytanie i ratuje caly przebieg.
    """
    missing = []
    with engine.connect() as conn:
        for qualified in OPTIMIZATION_TABLES:
            schema, table = qualified.split(".", 1)
            exists = conn.execute(text(
                "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = :s AND table_name = :t)"
            ), {"s": schema, "t": table}).scalar()
            if not exists:
                missing.append(qualified)
    if missing:
        raise RuntimeError(
            "Brak tabel w bazie: " + ", ".join(missing) + ". Naloz zalegle "
            "migracje z docker/postgres/init przed uruchomieniem optymalizacji, "
            "na przyklad:  docker exec -i urban_platform_db psql -U urban_user "
            "-d urban_db -f /docker-entrypoint-initdb.d/<plik>.sql"
        )
    log.info("Tabele wynikowe optymalizacji: wszystkie %d obecne",
             len(OPTIMIZATION_TABLES))


def purge_optimization(engine: Engine) -> dict[str, int]:
    """
    Delete all rows from the three optimization result tables.

    Used before writing a new budget sweep, so that scenario ids left over
    from an earlier sweep (a longer range, or a different weight setup) cannot
    survive alongside the current one.
    """
    counts: dict[str, int] = {}
    with engine.begin() as conn:
        # Order matters: the children of optimization_summary go first, so the
        # delete does not depend on the cascade being configured.
        for table in (
            "results.total_optimized_uplifts",
            "results.optimization_selection",
            "results.uplifts_optimization",
            "results.optimization_weights_setup",
            "results.optimization_summary",
        ):
            counts[table] = conn.execute(text(f"DELETE FROM {table}")).rowcount or 0
    log.info("Purged previous optimization results: %s", counts)
    return counts


def save_optimization(result, engine: Engine, purge: bool = False) -> dict[str, int]:
    """Persist optimization results to the database."""
    opt_ids = result.summary["optimization_id"].tolist()
    log.info(
        "Saving optimization results — %d scenario(s): %s ... %s",
        len(opt_ids), opt_ids[0], opt_ids[-1],
    )
    if purge:
        purge_optimization(engine)
    return {
        "results.optimization_summary":       _upsert_optimization_summary(result.summary, engine),
        "results.optimization_weights_setup": _upsert_optimization_weights(result.weights_df, engine),
        "results.uplifts_optimization":       _upsert_uplifts_optimization(result.uplifts_final, engine),
        "results.optimization_selection":     _upsert_optimization_selection(
            getattr(result, "selection_df", pd.DataFrame()), engine),
        "results.total_optimized_uplifts":    _upsert_total_optimized_uplifts(
            getattr(result, "totals_df", pd.DataFrame()), engine),
    }
