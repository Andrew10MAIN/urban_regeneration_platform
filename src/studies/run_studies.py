"""
Comparative causal studies: three estimators on one shared data bundle.

Runs every outcome defined in the ML config ("study") through two estimators
and a placebo check, then writes the results to the database and as CSV. Nothing in src/ml or
src/rf is modified — this script only *reads* their config and data loader, so
all three estimators receive byte-identical inputs: the same confounders, the
same post-minus-pre target, the same block alignment and the same forest
hyperparameters. Whatever differs between the three numbers is the method, not
the data.

Treatment is two-armed, exactly as the loader already provides it:
    d1nq — blocks regenerated directly
    1nq  — the first ring of neighbours around them

Estimators
----------
Both are two-armed and share the same inputs — delta y as the outcome, the
confounders listed for that study in the config, d1nq and 1nq as the treatment
arms. Only the Causal Forest produces per-block uplifts; DiD gives one
coefficient per arm, which is why the optimisation consumes Causal Forest
output and uses DiD as corroboration.

causal_forest : CausalForestDML, constructed exactly as src/ml/model.py does.
did           : a two-period difference-in-differences. With the target already
                expressed as a post-minus-pre difference, DiD collapses to
                OLS of that difference on the treatment dummies and the
                confounders; the arm coefficients are the DiD estimates.
                Standard errors are HC1-robust.

Placebo
-------
spatial     : the main sensitivity check. A fake two-armed treatment is placed
              inside the never-treated part of the city: a compact core of
              control blocks plays the part of "directly regenerated", and its
              Queen first ring plays the part of the spillover zone. Core
              blocks are drawn only from control blocks whose entire first ring
              is also control, so no real treatment leaks into either fake arm.
              The core may be split into a small number of clusters, which is
              how the real programme looks on the map as well. The outcome and
              the confounders are the real ones; only the assignment is
              invented. An effect that shows up here is produced by something
              other than the programme — geography, a common trend, or the
              estimator itself.
permutation : treatment labels are reshuffled across blocks at random, ignoring
              geography, and every estimator refitted. Gives a
              randomisation-inference p-value, but a shuffled assignment is
              spatially implausible, so it is the weaker of the two checks.
time        : the target difference is recomputed between two years that both
              predate the programme, with the real assignment left untouched.
              Needs two pre-programme years in mined.variables, so it is
              skipped for outcomes that do not have them, and the skip is
              reported rather than hidden.

Usage (inside the ml container)
-------------------------------
    docker compose --profile ml run --rm ml \\
        python src/studies/run_studies.py --config configs/ml/default_run.yaml

    # faster smoke test
    docker compose --profile ml run --rm ml \\
        python src/studies/run_studies.py --n-permutations 49

Output (default experiments/spatial_models/results/):
    effects.csv   one row per study x estimator x arm x estimand
    placebo.csv   permutation distributions and time-placebo estimates
    summary.csv   the verdict table: did the effect survive the placebo
"""

from __future__ import annotations

import argparse
import datetime
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.config import ModelConfig, PipelineConfig          # noqa: E402
from src.ml.data_loader import DataBundle, load_data           # noqa: E402

log = logging.getLogger("studies")

# Column index in DataBundle.T -> arm name used throughout the output
ARMS: dict[int, str] = {0: "d1nq", 1: "1nq"}
ARM_LABEL: dict[str, str] = {"d1nq": "direct", "1nq": "ring1"}

ESTIMATORS = ("causal_forest", "did")


# ── Estimators ───────────────────────────────────────────────────────────────

def _summarise(effects: np.ndarray, treated: np.ndarray) -> dict:
    """
    Turn a vector of per-block effects into ATE and ATT.

    The interval is the dispersion of block-level effects, mean +/- 1.96 se,
    which is the convention already used by the ML pipeline. It measures how
    much the effect varies between blocks, not the estimation error of the
    model itself, so the permutation p-value is the stricter of the two tests
    reported here.
    """
    out = {}
    for estimand, values in (("ATE", effects), ("ATT", effects[treated])):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        n = len(v)
        if n == 0:
            out[estimand] = dict(n=0, estimate=np.nan, se=np.nan,
                                 ci_low=np.nan, ci_high=np.nan)
            continue
        mean = float(v.mean())
        se = float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        out[estimand] = dict(
            n=n, estimate=mean, se=se,
            ci_low=mean - 1.96 * se if n > 1 else np.nan,
            ci_high=mean + 1.96 * se if n > 1 else np.nan,
        )
    return out


def causal_forest_ite(data: DataBundle, hp: dict, seed: int,
                      tune: bool = True) -> np.ndarray:
    """
    Efekty per kwartal z CausalForestDML, macierz (n_blokow, n_ramion).

    Las budowany jest dokladnie tak jak w src/ml/model.py, wiec przy tej samej
    konfiguracji i tym samym ziarnie zwraca te same liczby co pipeline ML.
    Kolumna 0 to ramie d1nq, kolumna 1 to 1nq.

    tune=False pomija wewnetrzne strojenie — tak wolaja te funkcje petle
    placebo, gdzie strojenie przy kazdym losowaniu byloby i wolne, i niespojne
    z testowanym oszacowaniem.
    """
    from econml.dml import CausalForestDML
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.multioutput import MultiOutputRegressor

    inner = dict(
        n_estimators=hp["n_estimators"],
        max_depth=hp.get("max_depth"),
        min_samples_leaf=hp["min_samples_leaf"],
        n_jobs=hp.get("n_jobs", 1),
    )
    np.random.seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CausalForestDML(
            model_y=RandomForestRegressor(**inner),
            model_t=MultiOutputRegressor(RandomForestRegressor(**inner)),
            cv=None,
            criterion=hp.get("criterion", "mse"),
            n_estimators=hp["n_estimators"],
            min_samples_leaf=hp["min_samples_leaf"],
            min_impurity_decrease=hp.get("min_impurity_decrease", 0.0),
            random_state=hp["random_state"],
        )
        if tune:
            model.tune(data.Y, data.T, X=data.X)
        model.fit(data.Y, data.T, X=data.X)
        pred = np.asarray(model.const_marginal_effect(data.X))
    return pred.reshape(len(data.X), -1)


def fit_causal_forest(data: DataBundle, hp: dict, seed: int,
                      tune: bool = True) -> tuple[dict, dict]:
    """CausalForestDML — ATE i ATT na kazde ramie."""
    pred = causal_forest_ite(data, hp, seed, tune=tune)
    result = {
        arm: _summarise(pred[:, j], data.T[:, j] == 1)
        for j, arm in ARMS.items()
    }
    return result, {"tuned": tune}


def fit_did(data: DataBundle, hp: dict, seed: int) -> tuple[dict, dict]:
    """
    Two-period DiD on the already-differenced outcome.

    Regressing the post-minus-pre change on the treatment dummies removes every
    block-level characteristic that is constant between the two periods, which
    is exactly the identification that a two-way fixed-effects DiD provides on
    two periods. The confounders enter as controls for differential trends.
    """
    import statsmodels.api as sm

    X = np.column_stack([data.T.astype(float), np.asarray(data.X, dtype=float)])
    names = [ARMS[0], ARMS[1]] + list(data.actual_confounders)
    design = sm.add_constant(pd.DataFrame(X, columns=names), has_constant="add")
    y = np.asarray(data.Y, dtype=float).ravel()

    fit = sm.OLS(y, design).fit(cov_type="HC1")

    result, diag = {}, {"r2": float(fit.rsquared), "n": int(fit.nobs)}
    for j, arm in ARMS.items():
        coef = float(fit.params[arm])
        se = float(fit.bse[arm])
        lo, hi = fit.conf_int().loc[arm]
        # A single coefficient per arm: the model assumes one common effect, so
        # ATE and ATT coincide by construction. Both rows are written so the
        # output lines up with the other two estimators.
        cell = dict(n=int((data.T[:, j] == 1).sum()), estimate=coef, se=se,
                    ci_low=float(lo), ci_high=float(hi))
        result[arm] = {"ATE": dict(cell, n=int(fit.nobs)), "ATT": cell}
        diag[f"p_value_{arm}"] = float(fit.pvalues[arm])
    return result, diag


def fit_drdid(data: DataBundle, hp: dict, seed: int) -> tuple[dict, dict]:
    """
    DR DiD Sant'Anny i Zhao — szczegoly i walidacja w src/studies/drdid.py.

    Import jest leniwy, bo drdid.py korzysta ze slownika ARMS zdefiniowanego
    tutaj; import na poziomie modulu zamknalby cykl.
    """
    from src.studies.drdid import fit_drdid as _impl
    return _impl(data, hp, seed)


# "drdid" jest zarejestrowany, ale swiadomie NIE wchodzi do ESTIMATORS, zeby
# domyslne zachowanie skryptu sie nie zmienilo. Wlacza sie go jawnie:
#   python src/studies/run_studies.py --estimators did,drdid
# albo wola sie go wprost z notebooka.
FITTERS = {
    "causal_forest": fit_causal_forest,
    "did": fit_did,
    "drdid": fit_drdid,
}


# ── Placebo ──────────────────────────────────────────────────────────────────

def _att_vector(result: dict) -> dict[str, float]:
    return {arm: result[arm]["ATT"]["estimate"] for arm in ARMS.values()}


class _quiet_fits:
    """
    Wycisza ostrzezenia estymatorow na czas petli placebo.

    Diagnostyka w rodzaju "las nie uzyl wskaznika leczenia" jest warta
    zobaczenia raz, przy dopasowaniu na danych rzeczywistych. Powtorzona przy
    kazdym z kilkudziesieciu losowan zasypuje log i ukrywa reszte przebiegu.
    """

    def __enter__(self):
        self._level = log.level
        log.setLevel(logging.ERROR)
        return self

    def __exit__(self, *exc):
        log.setLevel(self._level)
        return False


def permutation_placebo(data: DataBundle, hp: dict, seed: int,
                        estimators: tuple[str, ...], n_perm: int) -> pd.DataFrame:
    """
    Reshuffle the treatment assignment across blocks and refit everything.

    Rows of T are permuted as whole rows, so the joint structure of the two arms
    is preserved: the shuffled world has as many directly treated and as many
    ring blocks as the real one, just attached to different places. The real
    ATT is then compared against the distribution this produces.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_perm):
        order = rng.permutation(len(data.T))
        shuffled = DataBundle(
            Y=data.Y, X=data.X, T=data.T[order],
            uplift_base=data.uplift_base,
            actual_confounders=data.actual_confounders,
            confounder_years=data.confounder_years,
            n_blocks=data.n_blocks,
            target_pre_year=data.target_pre_year,
            target_post_year=data.target_post_year,
            block_ids=data.block_ids,
        )
        for name in estimators:
            try:
                kwargs = {"tune": False} if name == "causal_forest" else {}
                with _quiet_fits():
                    res, _ = FITTERS[name](shuffled, hp, seed + i + 1, **kwargs)
            except Exception as exc:                       # pragma: no cover
                log.debug("permutacja %d, %s: %s", i, name, exc)
                continue
            for arm, att in _att_vector(res).items():
                rows.append({"estimator": name, "arm": arm,
                             "permutation": i, "att": att})
        if n_perm >= 20 and (i + 1) % max(1, n_perm // 5) == 0:
            log.info("    permutacje: %d/%d", i + 1, n_perm)
    return pd.DataFrame(rows)


# ── Spatial placebo ──────────────────────────────────────────────────────────

def load_block_geometry(engine):
    """Geometrie kwartalow — potrzebne do zbudowania sasiedztwa Queen."""
    import geopandas as gpd
    gdf = gpd.read_postgis(
        "SELECT block_id, geometry FROM core.urban_blocks_geom",
        engine, geom_col="geometry")
    gdf["block_id"] = gdf["block_id"].astype(int)
    return gdf


def queen_neighbours(gdf) -> dict[int, list[int]]:
    """
    Sasiedztwo Queen: kwartaly stykajace sie granica, rowniez w jednym punkcie.

    To samo kryterium, ktorego uzywa pierscien 1nq w danych rzeczywistych, wiec
    sztuczna strefa oddzialywania powstaje dokladnie tak jak prawdziwa.
    """
    import geopandas as gpd
    sj = gpd.sjoin(gdf[["block_id", "geometry"]], gdf[["block_id", "geometry"]],
                   predicate="touches", how="inner")
    out: dict[int, list[int]] = {int(b): [] for b in gdf["block_id"]}
    for left, right in zip(sj["block_id_left"], sj["block_id_right"]):
        if left != right:
            out[int(left)].append(int(right))
    return {b: sorted(set(v)) for b, v in out.items()}


def _eligible_cores(block_ids: list[int], control: set[int],
                    neigh: dict[int, list[int]]) -> set[int]:
    """
    Kwartaly kontrolne, ktorych caly pierscien Q1 tez jest kontrolny.

    Warunek liczony jest na pelnej geometrii miasta, nie tylko na zbiorze
    estymacyjnego study: kwartal sasiadujacy z leczonym odpada nawet wtedy, gdy
    ten sasiad nie wszedl do proby. Dzieki temu zadna z obu sztucznych grup nie
    dotyka obszaru objetego programem.
    """
    pool = set(block_ids) & control
    return {b for b in pool
            if neigh.get(b) and all(nb in control for nb in neigh[b])}


def _components(nodes: set[int], neigh: dict[int, list[int]]) -> list[set[int]]:
    """Skladowe spojne podgrafu indukowanego na `nodes`."""
    seen: set[int] = set()
    out: list[set[int]] = []
    for start in sorted(nodes):
        if start in seen:
            continue
        comp, stack = {start}, [start]
        seen.add(start)
        while stack:
            u = stack.pop()
            for v in neigh.get(u, []):
                if v in nodes and v not in seen:
                    seen.add(v)
                    comp.add(v)
                    stack.append(v)
        out.append(comp)
    return sorted(out, key=len, reverse=True)


def _bfs_grow(seed: int, want: int, available: set[int],
              neigh: dict[int, list[int]]) -> set[int]:
    """Zwarty narost wszerz wokol ziarna, maksymalnie do `want` kwartalow."""
    cluster, frontier = {seed}, [seed]
    while len(cluster) < want and frontier:
        u = frontier.pop(0)
        for v in neigh.get(u, []):
            if v in available and v not in cluster:
                cluster.add(v)
                frontier.append(v)
                if len(cluster) >= want:
                    break
    return cluster


def _grow_clusters(eligible: set[int], neigh: dict[int, list[int]],
                   centroids: dict[int, tuple[float, float]],
                   target: int, n_clusters: int, rng) -> list[set[int]]:
    """
    Zwarte klastry sztucznego rdzenia o lacznej liczebnosci `target`.

    Ziarna sadzone sa w skladowych spojnych obszaru kwalifikujacego sie, od
    najwiekszej, bo ziarno w malej enklawie nie urosloby do zadanego rozmiaru.
    Drugie ziarno wybierane jest najdalej od pierwszego klastra, zeby oba nie
    zlaly sie w jedna plame. Jesli po pierwszym przebiegu brakuje kwartalow,
    istniejace klastry sa dorastane — nowych nie dokladamy, bo liczba klastrow
    jest parametrem badania, a nie czyms, co algorytm moze sobie zwiekszyc.
    """
    comps = [c for c in _components(eligible, neigh) if c]
    if not comps:
        return []

    clusters: list[set[int]] = []
    taken: set[int] = set()

    for c in range(n_clusters):
        want = target // n_clusters + (1 if c < target % n_clusters else 0)
        usable = [comp - taken for comp in comps]
        usable = [u for u in usable if u]
        if not usable:
            break
        # skladowa, ktora jest w stanie pomiescic kwote; w ostatecznosci najwieksza
        fitting = [u for u in usable if len(u) >= want] or [max(usable, key=len)]
        if not taken:
            comp = fitting[rng.integers(len(fitting))]
            seed = sorted(comp)[rng.integers(len(comp))]
        else:
            candidates = [b for u in fitting for b in u]
            seed = max(candidates, key=lambda b: min(
                (centroids[b][0] - centroids[t][0]) ** 2 +
                (centroids[b][1] - centroids[t][1]) ** 2 for t in taken))
            comp = next(u for u in fitting if seed in u)

        cluster = _bfs_grow(seed, want, comp, neigh)
        clusters.append(cluster)
        taken |= cluster

    # dorastanie, gdy pierwszy przebieg nie dobil do celu
    while sum(len(c) for c in clusters) < target:
        grew = False
        for cluster in clusters:
            if sum(len(c) for c in clusters) >= target:
                break
            available = (eligible - taken) | cluster
            bigger = _bfs_grow(next(iter(cluster)), len(cluster) + 1, available, neigh)
            if len(bigger) > len(cluster):
                taken |= bigger - cluster
                cluster |= bigger
                grew = True
        if not grew:
            break
    return clusters


def spatial_placebo_assignment(data: DataBundle, control: set[int],
                               neigh: dict[int, list[int]],
                               centroids: dict[int, tuple[float, float]],
                               n_clusters: int, rng) -> tuple[np.ndarray, dict] | None:
    """
    Sztuczne przypisanie do dwoch ramion wewnatrz obszaru kontrolnego.

    Rdzen ma tyle kwartalow, ile realnie zrewitalizowano w tym study, zeby
    precyzja oszacowania byla porownywalna. Pierscien powstaje jako sasiedzi Q1
    rdzenia — moze wyjsc wiekszy lub mniejszy od prawdziwego, bo zalezy od
    ksztaltu zabudowy w wylosowanym miejscu.

    Zwraca None, gdy w obszarze kontrolnym nie da sie znalezc ani jednego
    kwalifikujacego sie kwartalu.
    """
    block_ids = list(data.block_ids)
    index = {b: i for i, b in enumerate(block_ids)}
    target = int((data.T[:, 0] == 1).sum())

    eligible = _eligible_cores(block_ids, control, neigh)
    if not eligible:
        return None

    clusters = _grow_clusters(eligible, neigh, centroids, target, n_clusters, rng)
    core = set().union(*clusters) if clusters else set()
    if not core:
        return None

    # pierscien: sasiedzi Q1 rdzenia, w obrebie proby, poza samym rdzeniem
    ring = {nb for b in core for nb in neigh.get(b, [])
            if nb in index and nb not in core}

    T = np.zeros_like(data.T)
    for b in core:
        T[index[b], 0] = 1
    for b in ring:
        T[index[b], 1] = 1

    info = {
        "core_blocks": sorted(core),
        "ring_blocks": sorted(ring),
        "n_core": len(core),
        "n_ring": len(ring),
        "n_core_target": target,
        "n_clusters": len([c for c in clusters if c]),
        "n_eligible": len(eligible),
    }
    return T, info


def spatial_placebo(data: DataBundle, hp: dict, estimators: tuple[str, ...],
                    control: set[int], neigh: dict[int, list[int]],
                    centroids: dict[int, tuple[float, float]],
                    n_draws: int, n_clusters: int, seed: int
                    ) -> tuple[pd.DataFrame, list[dict]]:
    """
    Powtarza losowanie sztucznego przypisania i za kazdym razem liczy ATT.

    Jedno losowanie moglo by trafic w nietypowy fragment miasta, wiec zamiast
    pojedynczego testu dostajemy rozklad: udzial losowan, w ktorych wyszedl
    efekt istotny, jest miara tego, jak czesto metoda znajduje efekt tam, gdzie
    zadnego nie bylo.
    """
    rng = np.random.default_rng(seed)
    rows, draws_info = [], []
    for d in range(n_draws):
        made = spatial_placebo_assignment(data, control, neigh, centroids,
                                          n_clusters, rng)
        if made is None:
            log.warning("    losowanie %d: brak kwalifikujacych sie kwartalow", d)
            break
        T_fake, info = made
        info["draw"] = d
        draws_info.append(info)

        fake = DataBundle(
            Y=data.Y, X=data.X, T=T_fake,
            uplift_base=data.uplift_base,
            actual_confounders=data.actual_confounders,
            confounder_years=data.confounder_years,
            n_blocks=data.n_blocks,
            target_pre_year=data.target_pre_year,
            target_post_year=data.target_post_year,
            block_ids=data.block_ids,
        )
        for name in estimators:
            try:
                kwargs = {"tune": False} if name == "causal_forest" else {}
                with _quiet_fits():
                    res, _ = FITTERS[name](fake, hp, seed + d + 1, **kwargs)
            except Exception as exc:                        # pragma: no cover
                log.debug("placebo przestrzenne %d, %s: %s", d, name, exc)
                continue
            for arm in ARMS.values():
                cell = res[arm]["ATT"]
                rows.append({
                    "draw": d, "estimator": name, "arm": arm,
                    "att": cell["estimate"], "ci_low": cell["ci_low"],
                    "ci_high": cell["ci_high"], "n": cell["n"],
                    "significant": bool(
                        np.isfinite(cell["ci_low"]) and np.isfinite(cell["ci_high"])
                        and (cell["ci_low"] > 0 or cell["ci_high"] < 0)),
                })
        if n_draws >= 10 and (d + 1) % max(1, n_draws // 5) == 0:
            log.info("    losowania placebo: %d/%d", d + 1, n_draws)
    return pd.DataFrame(rows), draws_info


# ── Persistence ──────────────────────────────────────────────────────────────

DID_PREFIX = "DID"
DID_MODEL_TYPE = "Difference-in-differences, two treatment arms"


def did_model_id(cf_model_id: str) -> str:
    """
    Identyfikator modelu DiD odpowiadajacy danemu modelowi CF.

    Numer pozostaje ten sam, zmienia sie wylacznie prefiks, wiec
    CF00000000002 i DID00000000002 to ten sam outcome, te same confoundery i
    te same okresy — roznia sie tylko metoda. Dzieki temu results.models
    czyta sie bez dodatkowej tabeli mapujacej.
    """
    digits = cf_model_id.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_")
    if not digits:
        raise ValueError(f"model_id bez czesci numerycznej: {cf_model_id!r}")
    return f"{DID_PREFIX}{digits}"


def write_did_model(engine, model_cfg: ModelConfig, data: DataBundle) -> str:
    """
    Zapisuje model DiD do results.models i jego regresory do results.features.

    results.hyperparameters zostaje pusta dla DiD — ta metoda nie ma
    hiperparametrow do nastrojenia. Specyfikacja jest w model_type, a lista
    kontroli w results.features, wiec przebieg da sie odtworzyc bez nich.
    """
    from sqlalchemy import text

    model_id = did_model_id(model_cfg.model_id)
    run_at = datetime.datetime.now(tz=datetime.timezone.utc)

    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO results.models
                (model_id, model_type, random_seed, target_id,
                 pre_period, post_period, run_at)
            VALUES (:model_id, :model_type, NULL, :target_id,
                    :pre_period, :post_period, :run_at)
            ON CONFLICT (model_id) DO UPDATE SET
                model_type  = EXCLUDED.model_type,
                random_seed = EXCLUDED.random_seed,
                target_id   = EXCLUDED.target_id,
                pre_period  = EXCLUDED.pre_period,
                post_period = EXCLUDED.post_period,
                run_at      = EXCLUDED.run_at
        """), {
            "model_id": model_id,
            "model_type": DID_MODEL_TYPE,
            "target_id": model_cfg.target_variable,
            "pre_period": int(data.target_pre_year),
            "post_period": int(data.target_post_year),
            "run_at": run_at,
        })

        conn.execute(text("DELETE FROM results.features WHERE model_id = :m"),
                     {"m": model_id})
        rows = [
            {"model_id": model_id, "feature_no": i, "var_id": var,
             "year": int(data.confounder_years[var])}
            for i, var in enumerate(data.actual_confounders)
        ]
        if rows:
            conn.execute(text("""
                INSERT INTO results.features (model_id, feature_no, var_id, year)
                VALUES (:model_id, :feature_no, :var_id, :year)
            """), rows)

    log.info("  results.models: %s (%d regresorow)", model_id, len(rows))
    return model_id


def write_att_estimates(engine, rows: list[dict]) -> int:
    """Nadpisuje wiersze results.att_estimates dla podanych par model-ramie."""
    from sqlalchemy import text

    if not rows:
        return 0
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO results.att_estimates
                (model_id, target, treatment, att, att_ci_low, att_ci_high,
                 placebo_spatial_att_absmax, placebo_spatial_share_significant,
                 p_spatial, verdict, verdict_detail, caveat, run_at)
            VALUES
                (:model_id, :target, :treatment, :att, :att_ci_low, :att_ci_high,
                 :placebo_spatial_att_absmax, :placebo_spatial_share_significant,
                 :p_spatial, :verdict, :verdict_detail, :caveat, :run_at)
            ON CONFLICT (model_id, treatment) DO UPDATE SET
                target                            = EXCLUDED.target,
                att                               = EXCLUDED.att,
                att_ci_low                        = EXCLUDED.att_ci_low,
                att_ci_high                       = EXCLUDED.att_ci_high,
                placebo_spatial_att_absmax        = EXCLUDED.placebo_spatial_att_absmax,
                placebo_spatial_share_significant = EXCLUDED.placebo_spatial_share_significant,
                p_spatial                         = EXCLUDED.p_spatial,
                verdict                           = EXCLUDED.verdict,
                verdict_detail                    = EXCLUDED.verdict_detail,
                caveat                            = EXCLUDED.caveat,
                run_at                            = EXCLUDED.run_at
        """), rows)
    log.info("results.att_estimates: zapisano %d wierszy", len(rows))
    return len(rows)


def write_placebo_draws(engine, df: pd.DataFrame, placebo_type: str) -> int:
    """
    Zapisuje pojedyncze losowania placebo do results.placebo_draws.

    Wierszy jest tyle, ile losowan razy estymatory razy ramiona, czyli przy
    domyslnych 50 losowaniach i trzech studies okolo szescset — tyle wazy caly
    rozklad, z ktorego powstaje werdykt. Agregaty w results.att_estimates nie
    wystarczaja, zeby ten rozklad narysowac, a plik CSV nadpisuje sie przy
    kazdym uruchomieniu, wiec rysunek do pracy nie powinien na nim wisiec.

    Wiersze danego (model, typ placebo) sa najpierw usuwane, a nie tylko
    nadpisywane. Przebieg z mniejsza liczba losowan zostawilby inaczej ogon
    poprzedniego, dluzszego rozkladu i histogram mieszalby dwa przebiegi.

    df musi miec kolumny study, estimator, arm, att oraz indeks losowania pod
    nazwa draw albo permutation. Przedzial, licznosc i flaga istotnosci sa
    opcjonalne: placebo przestrzenne je zwraca, permutacyjne nie liczy ich dla
    kazdego losowania, bo do rozkladu referencyjnego potrzebny jest sam punkt.
    """
    from sqlalchemy import bindparam, text

    if df is None or df.empty:
        return 0

    frame = df.copy()
    if "draw" not in frame.columns:
        if "permutation" not in frame.columns:
            raise ValueError(
                "placebo draws: brak kolumny 'draw' ani 'permutation' — "
                f"dostepne: {list(frame.columns)}")
        frame = frame.rename(columns={"permutation": "draw"})
    for col in ("ci_low", "ci_high", "n", "significant"):
        if col not in frame.columns:
            frame[col] = np.nan

    def _f(value):
        return None if pd.isna(value) else float(value)

    rows: list[dict] = []
    for r in frame.itertuples():
        model_id = r.study if r.estimator == "causal_forest" else did_model_id(r.study)
        rows.append({
            "model_id":     model_id,
            "placebo_type": placebo_type,
            "draw":         int(r.draw),
            "treatment":    r.arm,
            "att":          _f(r.att),
            "att_ci_low":   _f(r.ci_low),
            "att_ci_high":  _f(r.ci_high),
            "n_blocks":     None if pd.isna(r.n) else int(r.n),
            "significant":  None if pd.isna(r.significant) else bool(r.significant),
        })

    model_ids = sorted({row["model_id"] for row in rows})
    run_at = datetime.datetime.now(tz=datetime.timezone.utc)
    for row in rows:
        row["run_at"] = run_at

    with engine.begin() as conn:
        conn.execute(
            text("DELETE FROM results.placebo_draws "
                 "WHERE placebo_type = :t AND model_id IN :ids")
            .bindparams(bindparam("ids", expanding=True)),
            {"t": placebo_type, "ids": model_ids},
        )
        conn.execute(text("""
            INSERT INTO results.placebo_draws
                (model_id, placebo_type, draw, treatment, att, att_ci_low,
                 att_ci_high, n_blocks, significant, run_at)
            VALUES
                (:model_id, :placebo_type, :draw, :treatment, :att, :att_ci_low,
                 :att_ci_high, :n_blocks, :significant, :run_at)
        """), rows)

    log.info("results.placebo_draws: zapisano %d wierszy (%s, modele %s)",
             len(rows), placebo_type, model_ids)
    return len(rows)


def _two_sided_p(real: float, draws: np.ndarray) -> float:
    """Randomisation-inference p-value, with the observed value counted in."""
    draws = draws[np.isfinite(draws)]
    if len(draws) == 0 or not np.isfinite(real):
        return np.nan
    return float((1 + np.sum(np.abs(draws) >= abs(real))) / (len(draws) + 1))


def time_placebo_config(model_cfg: ModelConfig, mined_years: list[int],
                        programme_start: int) -> ModelConfig | None:
    """
    Build a config whose post-period also predates the programme.

    Looks for the two latest years of the outcome that are both earlier than
    the programme start and returns a copy of the model config pointed at them.
    Returns None when the outcome does not have two such years — the case for
    an outcome measured once before and once after, where no placebo window
    exists at all.
    """
    pre_years = sorted(y for y in mined_years if y < programme_start)
    if len(pre_years) < 2:
        return None
    placebo_pre, placebo_post = pre_years[-2], pre_years[-1]
    return model_cfg.override(pre_period=placebo_pre, post_period=placebo_post)


# ── Driver ───────────────────────────────────────────────────────────────────

def _rows_from_result(result: dict, diag: dict, study: str, target: str,
                      estimator: str, period: str, pre: int, post: int,
                      n_blocks: int) -> list[dict]:
    rows = []
    for arm in ARMS.values():
        for estimand in ("ATE", "ATT"):
            cell = result[arm][estimand]
            rows.append({
                "study": study, "target": target, "estimator": estimator,
                "arm": arm, "arm_label": ARM_LABEL[arm], "estimand": estimand,
                "period": period, "pre_period": pre, "post_period": post,
                "n_blocks": n_blocks, "n": cell["n"],
                "estimate": cell["estimate"], "se": cell["se"],
                "ci_low": cell["ci_low"], "ci_high": cell["ci_high"],
                "significant_ci": bool(
                    np.isfinite(cell["ci_low"]) and np.isfinite(cell["ci_high"])
                    and (cell["ci_low"] > 0 or cell["ci_high"] < 0)),
                **{f"diag_{k}": v for k, v in diag.items()},
            })
    return rows


def run(config_path: Path, out_dir: Path, *, n_perm: int,
        placebo_mode: str, estimators: tuple[str, ...],
        programme_start: int, studies: list[str] | None,
        n_placebo_draws: int, n_placebo_clusters: int,
        engine, write_db: bool = True) -> dict[str, pd.DataFrame]:
    config = PipelineConfig.from_yaml(config_path)
    model_configs = [m for m in config.model_configs
                     if studies is None or m.model_id in studies]
    if not model_configs:
        raise ValueError(f"Zadne study nie pasuje do {studies}")

    mined_years_by_var = _mined_years(engine)

    wants_spatial = placebo_mode in ("spatial", "all")
    neigh: dict[int, list[int]] = {}
    centroids: dict[int, tuple[float, float]] = {}
    control: set[int] = set()
    if wants_spatial:
        gdf = load_block_geometry(engine)
        neigh = queen_neighbours(gdf)
        centroids = {int(r.block_id): (r.geometry.centroid.x, r.geometry.centroid.y)
                     for r in gdf.itertuples()}
        post = int(max(m.post_period for m in model_configs))
        ub = pd.read_sql("SELECT block_id, year, treated_all FROM core.urban_blocks",
                         engine)
        ub["year"] = pd.to_datetime(ub["year"])
        at_post = ub[ub["year"] == pd.Timestamp(f"{post}-01-01")]
        control = set(at_post.loc[at_post["treated_all"] == 0, "block_id"].astype(int))
        log.info("geometria: %d kwartalow, %d kontrolnych na %d",
                 len(gdf), len(control), post)

    effect_rows: list[dict] = []
    placebo_rows: list[pd.DataFrame] = []
    spatial_rows: list[pd.DataFrame] = []
    spatial_draw_rows: list[dict] = []
    summary_rows: list[dict] = []

    for model_cfg in model_configs:
        t0 = time.time()
        log.info("=" * 70)
        log.info("STUDY %s — %s", model_cfg.model_id, model_cfg.target_variable)
        log.info("=" * 70)

        data = load_data(model_cfg, engine)
        hp = model_cfg.hyperparameters
        log.info("  bloki=%d  confoundery=%s  pre=%d  post=%d",
                 data.n_blocks, data.actual_confounders,
                 data.target_pre_year, data.target_post_year)
        log.info("  traktowane: d1nq=%d  1nq=%d",
                 int((data.T[:, 0] == 1).sum()), int((data.T[:, 1] == 1).sum()))

        # Model CF jest juz w results.models — zapisuje go pipeline ML. Tutaj
        # dokladamy jego odpowiednik DiD, zeby oba estymatory byly opisane w
        # bazie tym samym numerem i tym samym zestawem regresorow.
        if write_db and "did" in estimators:
            write_did_model(engine, model_cfg, data)

        real: dict[str, dict] = {}
        for name in estimators:
            t_est = time.time()
            res, diag = FITTERS[name](data, hp, config.model_configs[0].random_seed)
            real[name] = res
            effect_rows += _rows_from_result(
                res, diag, model_cfg.model_id, model_cfg.target_variable, name,
                "real", data.target_pre_year, data.target_post_year, data.n_blocks)
            atts = _att_vector(res)
            log.info("  %-14s ATT d1nq=%+.4f  1nq=%+.4f   (%.1fs)",
                     name, atts["d1nq"], atts["1nq"], time.time() - t_est)

        # ── placebo przestrzenne ─────────────────────────────────────────────
        spatial = pd.DataFrame()
        if wants_spatial:
            log.info("  placebo przestrzenne: %d losowan, do %d klastrow",
                     n_placebo_draws, n_placebo_clusters)
            spatial, draws_info = spatial_placebo(
                data, hp, estimators, control, neigh, centroids,
                n_placebo_draws, n_placebo_clusters, hp["random_state"])
            if draws_info:
                first = draws_info[0]
                log.info("    rdzen %d kwartalow (cel %d), pierscien %d, "
                         "kwalifikujacych sie %d",
                         first["n_core"], first["n_core_target"],
                         first["n_ring"], first["n_eligible"])
            if not spatial.empty:
                spatial.insert(0, "study", model_cfg.model_id)
                spatial_rows.append(spatial)
                for info in draws_info:
                    spatial_draw_rows.append({
                        "study": model_cfg.model_id, "draw": info["draw"],
                        "n_core": info["n_core"], "n_ring": info["n_ring"],
                        "n_clusters": info["n_clusters"],
                        "n_eligible": info["n_eligible"],
                        "core_blocks": ",".join(map(str, info["core_blocks"])),
                        "ring_blocks": ",".join(map(str, info["ring_blocks"])),
                    })
            else:
                log.warning("    placebo przestrzenne nie wyprodukowalo wynikow")

        # ── placebo permutacyjne ─────────────────────────────────────────────
        perm = pd.DataFrame()
        if placebo_mode in ("permutation", "all") and n_perm > 0:
            log.info("  placebo permutacyjne: %d losowan", n_perm)
            perm = permutation_placebo(data, hp, hp["random_state"],
                                       estimators, n_perm)
            if not perm.empty:
                perm.insert(0, "study", model_cfg.model_id)
                placebo_rows.append(perm)

        # ── placebo czasowe ──────────────────────────────────────────────────
        placebo_cfg = None
        if placebo_mode in ("time", "all"):
            years = mined_years_by_var.get(model_cfg.target_variable, [])
            placebo_cfg = time_placebo_config(model_cfg, years, programme_start)
            if placebo_cfg is None:
                log.warning(
                    "  placebo czasowe pominiete: %s ma przed %d tylko lata %s "
                    "— potrzebne sa dwa",
                    model_cfg.target_variable, programme_start,
                    [y for y in years if y < programme_start])

        placebo_real: dict[str, dict] = {}
        if placebo_cfg is not None:
            try:
                pdata = load_data(placebo_cfg, engine)
                log.info("  placebo czasowe: pre=%d post=%d (bloki=%d)",
                         pdata.target_pre_year, pdata.target_post_year, pdata.n_blocks)
                for name in estimators:
                    res, diag = FITTERS[name](pdata, hp, hp["random_state"])
                    placebo_real[name] = res
                    effect_rows += _rows_from_result(
                        res, diag, model_cfg.model_id, model_cfg.target_variable,
                        name, "placebo_time", pdata.target_pre_year,
                        pdata.target_post_year, pdata.n_blocks)
                    atts = _att_vector(res)
                    log.info("  %-14s placebo ATT d1nq=%+.4f  1nq=%+.4f",
                             name, atts["d1nq"], atts["1nq"])
            except Exception as exc:
                log.warning("  placebo czasowe nie powiodlo sie: %s", exc)

        # ── werdykt ──────────────────────────────────────────────────────────
        for name in estimators:
            for arm in ARMS.values():
                att = real[name][arm]["ATT"]["estimate"]
                draws = (perm.loc[(perm.estimator == name) & (perm.arm == arm), "att"].to_numpy()
                         if not perm.empty else np.array([]))
                p_perm = _two_sided_p(att, draws)
                cell_real = real[name][arm]["ATT"]
                row = {
                    "study": model_cfg.model_id,
                    "target": model_cfg.target_variable,
                    "estimator": name, "arm": arm, "arm_label": ARM_LABEL[arm],
                    "att": att,
                    "ci_low": cell_real["ci_low"],
                    "ci_high": cell_real["ci_high"],
                    "significant_ci": bool(
                        np.isfinite(cell_real["ci_low"]) and np.isfinite(cell_real["ci_high"])
                        and (cell_real["ci_low"] > 0 or cell_real["ci_high"] < 0)),
                    "p_permutation": p_perm,
                    "n_permutations": int(len(draws)),
                    "significant_permutation": bool(np.isfinite(p_perm) and p_perm < 0.05),
                }

                # placebo przestrzenne: rozklad ATT z losowan w obszarze kontrolnym
                sp = (spatial.loc[(spatial.estimator == name) & (spatial.arm == arm)]
                      if not spatial.empty else pd.DataFrame())
                if len(sp):
                    sp_att = sp["att"].to_numpy(dtype=float)
                    row.update({
                        "placebo_spatial_draws": int(len(sp)),
                        "placebo_spatial_att_mean": float(np.nanmean(sp_att)),
                        "placebo_spatial_att_absmax": float(np.nanmax(np.abs(sp_att))),
                        "placebo_spatial_share_significant": float(sp["significant"].mean()),
                        # udzial losowan, w ktorych sztuczny efekt dorownal
                        # prawdziwemu co do wartosci bezwzglednej
                        "p_spatial": _two_sided_p(att, sp_att),
                        "placebo_spatial_fails": bool(sp["significant"].mean() > 0.10),
                    })
                else:
                    row.update({
                        "placebo_spatial_draws": 0,
                        "placebo_spatial_att_mean": np.nan,
                        "placebo_spatial_att_absmax": np.nan,
                        "placebo_spatial_share_significant": np.nan,
                        "p_spatial": np.nan,
                        "placebo_spatial_fails": None,
                    })
                if name in placebo_real:
                    pcell = placebo_real[name][arm]["ATT"]
                    row.update({
                        "placebo_att": pcell["estimate"],
                        "placebo_ci_low": pcell["ci_low"],
                        "placebo_ci_high": pcell["ci_high"],
                        "placebo_significant": bool(
                            np.isfinite(pcell["ci_low"]) and np.isfinite(pcell["ci_high"])
                            and (pcell["ci_low"] > 0 or pcell["ci_high"] < 0)),
                    })
                else:
                    row.update({"placebo_att": np.nan, "placebo_ci_low": np.nan,
                                "placebo_ci_high": np.nan, "placebo_significant": None})
                summary_rows.append(row)

        log.info("  study zamkniete w %.1fs", time.time() - t0)

    effects = pd.DataFrame(effect_rows)
    placebo = pd.concat(placebo_rows, ignore_index=True) if placebo_rows else pd.DataFrame()
    spatial_all = pd.concat(spatial_rows, ignore_index=True) if spatial_rows else pd.DataFrame()
    spatial_draws = pd.DataFrame(spatial_draw_rows)
    summary = pd.DataFrame(summary_rows)

    # Werdykt opiera sie na WIELKOSCI efektu wzgledem rozkladu placebo, a nie
    # na tym, czy przedzialy placebo wykluczaja zero.
    #
    # Powod: przedzial raportowany przez _summarise dla Causal Forest i
    # S-learnera to rozrzut efektow miedzy blokami podzielony przez pierwiastek
    # z ich liczby, wiec przy dwustu kilkudziesieciu blokach jest bardzo waski
    # i prawie kazda niezerowa srednia wychodzi "istotna". Dla DiD przedzial
    # pochodzi z regresji i znaczy co innego. Reguly oparte na tych przedzialach
    # nie sa wiec porownywalne miedzy estymatorami — porownywalna jest skala
    # efektu zestawiona z tym, co ten sam estymator produkuje na sztucznym
    # leczeniu w obszarze kontrolnym.
    #
    # Progu na p_spatial tez nie stosujemy: przy n losowaniach najmniejsza
    # osiagalna wartosc to 1/(n+1), wiec prog 0.05 bylby testem liczby
    # powtorzen, nie efektu.
    # Opisy po angielsku, bo trafiaja do results.att_estimates i dalej do
    # tabel w pracy; sama decyzja jest zwracana osobno jako wartosc logiczna, a
    # nie odczytywana z poczatku napisu, zeby zmiana brzmienia opisu nigdy nie
    # mogla przestawic bramki do optymalizacji.
    def _flag(value) -> bool:
        """
        Flaga logiczna, ktora moze byc nieustawiona.
        Brakujaca wartosc znaczy "nie wiemy", czyli dla decyzji False.

        Potrzebne, bo bool(nan) jest w Pythonie PRAWDZIWE. Kolumna
        placebo_significant jest pusta, kiedy placebo czasowego nie liczono — w
        pamieci to None i zwykly if dzialal, ale po przejsciu przez CSV ta sama
        kolumna ma typ float i wszystkie jej puste wartosci staja sie nan.
        Goly if odrzucalby wtedy kazda pare z powodu placebo czasowego, ktorego
        nigdy nie uruchomiono — w tym jedyna pare, ktora przechodzi.
        """
        return bool(value) if pd.notna(value) else False

    def _verdict(r) -> tuple[bool, str]:
        significant = (_flag(r.get("significant_permutation"))
                       or _flag(r.get("significant_ci")))
        if not significant:
            return False, "not significant"
        if r.get("placebo_spatial_draws", 0) == 0:
            return False, "significant, spatial placebo unavailable"
        absmax = r.get("placebo_spatial_att_absmax", np.nan)
        if np.isfinite(absmax) and abs(r["att"]) <= absmax:
            return False, "significant but does not exceed placebo — rejected"
        if _flag(r.get("placebo_significant")):
            return False, "significant but time placebo shows an effect too — rejected"
        return True, "significant and passes placebo"

    def _warning(r) -> str:
        notes = []
        share = r.get("placebo_spatial_share_significant", np.nan)
        if np.isfinite(share) and share > 0.10:
            notes.append(
                f"fake treatment comes out significant in {share:.0%} of draws — "
                "this estimator's interval is too narrow to establish "
                "significance on its own")
        absmax = r.get("placebo_spatial_att_absmax", np.nan)
        if np.isfinite(absmax) and absmax > 0 and abs(r["att"]) < 2 * absmax:
            notes.append("effect smaller than twice the largest placebo")
        if r.get("placebo_spatial_draws", 0) and r.get("placebo_spatial_draws") < 20:
            notes.append("fewer than 20 placebo draws")
        return "; ".join(notes)

    if not summary.empty:
        # Dwie kolumny zamiast jednej: verdict ma tylko dwie dopuszczalne
        # wartosci, bo to on steruje tym, co wejdzie do optymalizacji, a
        # verdict_detail zachowuje powod decyzji do opisu w pracy.
        decided = [_verdict(r) for _, r in summary.iterrows()]
        summary["verdict_detail"] = [detail for _, detail in decided]
        summary["verdict"] = [
            "passes_placebo_test" if passed else "not_passes_placebo_test"
            for passed, _ in decided
        ]
        summary["caveat"] = summary.apply(_warning, axis=1)

        # model_id niesie zarowno estymator, jak i outcome: CF00000000002 i
        # DID00000000002 to ten sam study policzony dwiema metodami.
        summary["model_id"] = [
            r.study if r.estimator == "causal_forest" else did_model_id(r.study)
            for r in summary.itertuples()
        ]

    # CSV przed zapisem do bazy, celowo. Przebieg to kilka minut dopasowan na
    # losowaniach placebo, a zapis do bazy moze sie wysypac na czyms calkowicie
    # od nich niezaleznym — brakujacej migracji, zajetym poloczeniu, kluczu
    # obcym. Wyjatek po zrzuceniu plikow kosztuje ponowne wstawienie wierszy,
    # wyjatek przed nim kosztuje cale obliczenia.
    out_dir.mkdir(parents=True, exist_ok=True)
    effects.to_csv(out_dir / "effects.csv", index=False)
    placebo.to_csv(out_dir / "placebo.csv", index=False)
    spatial_all.to_csv(out_dir / "placebo_spatial.csv", index=False)
    spatial_draws.to_csv(out_dir / "placebo_spatial_draws.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    log.info("zapisano do %s", out_dir)

    if not summary.empty and write_db:
        run_at = datetime.datetime.now(tz=datetime.timezone.utc)
        write_att_estimates(engine, [{
            "model_id": r.model_id,
            "target": r.target,
            "treatment": r.arm,
            "att": None if pd.isna(r.att) else float(r.att),
            "att_ci_low": None if pd.isna(r.ci_low) else float(r.ci_low),
            "att_ci_high": None if pd.isna(r.ci_high) else float(r.ci_high),
            "placebo_spatial_att_absmax":
                None if pd.isna(r.placebo_spatial_att_absmax)
                else float(r.placebo_spatial_att_absmax),
            "placebo_spatial_share_significant":
                None if pd.isna(r.placebo_spatial_share_significant)
                else float(r.placebo_spatial_share_significant),
            "p_spatial": None if pd.isna(r.p_spatial) else float(r.p_spatial),
            "verdict": r.verdict,
            "verdict_detail": r.verdict_detail,
            # Brak uwag zapisywany jako NULL, a nie pusty napis — inaczej
            # "nie ma zastrzezen" i "zastrzezenie o zerowej dlugosci" byloby
            # w SQL tym samym.
            "caveat": r.caveat or None,
            "run_at": run_at,
        } for r in summary.itertuples()])

        # Caly rozklad placebo, nie tylko jego agregaty — bez tego rysunku
        # wrazliwosci nie da sie odtworzyc z samej bazy. Zapis idzie po
        # write_att_estimates, bo obie tabele wskazuja na results.models i
        # modele DiD musza byc juz zapisane.
        for placebo_type, frame in (
            ("spatial",     spatial_all),
            ("permutation", placebo),
        ):
            if frame is not None and not frame.empty:
                write_placebo_draws(engine, frame, placebo_type)

    return {"effects": effects, "placebo": placebo, "summary": summary,
            "placebo_spatial": spatial_all, "placebo_spatial_draws": spatial_draws}


def _mined_years(engine) -> dict[str, list[int]]:
    """Lata dostepne dla kazdej zmiennej w mined.variables."""
    df = pd.read_sql(
        "SELECT var_id, year FROM mined.variables GROUP BY var_id, year", engine)
    df["year"] = pd.to_datetime(df["year"]).dt.year
    return df.groupby("var_id")["year"].apply(lambda s: sorted(s.unique())).to_dict()


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(ROOT / "configs" / "ml" / "default_run.yaml"))
    p.add_argument("--out-dir",
                   default=str(ROOT / "experiments" / "spatial_models" / "results"))
    p.add_argument("--placebo", choices=["spatial", "permutation", "time", "all", "none"],
                   default="spatial",
                   help="rodzaj analizy wrazliwosci; 'all' uruchamia wszystkie trzy")
    p.add_argument("--n-placebo-draws", type=int, default=50,
                   help="losowania sztucznego leczenia w obszarze kontrolnym; "
                        "ponizej ~20 rozklad placebo jest zbyt rzadki, by cos z "
                        "niego wnioskowac")
    p.add_argument("--n-placebo-clusters", type=int, default=2,
                   help="na ile zwartych klastrow dzieli sie sztuczny rdzen")
    p.add_argument("--n-permutations", type=int, default=199,
                   help="losowania placebo permutacyjnego (0 wylacza)")
    p.add_argument("--estimators", default=",".join(ESTIMATORS),
                   help=f"podzbior z: {', '.join(ESTIMATORS)}")
    p.add_argument("--studies", default=None,
                   help="model_id po przecinku; domyslnie wszystkie z configu")
    p.add_argument("--programme-start", type=int, default=2020,
                   help="rok startu programu — granica okna placebo czasowego")
    p.add_argument("--no-write-db", action="store_true",
                   help="nie zapisuj modeli DiD ani results.att_estimates; "
                        "wyniki trafiaja tylko do CSV")
    return p.parse_args(argv)


def main(argv=None) -> int:
    import os
    from sqlalchemy import create_engine

    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        log.error("DATABASE_URL nie jest ustawiony")
        return 1
    engine = create_engine(db_url, pool_pre_ping=True)
    log.info("baza: %s", db_url.split("@")[-1])

    estimators = tuple(e.strip() for e in args.estimators.split(",") if e.strip())
    unknown = set(estimators) - set(ESTIMATORS)
    if unknown:
        log.error("nieznane estymatory: %s", sorted(unknown))
        return 1

    placebo_mode = args.placebo
    n_perm = args.n_permutations if placebo_mode in ("permutation", "all") else 0

    t0 = time.time()
    out = run(
        Path(args.config), Path(args.out_dir),
        n_perm=n_perm, placebo_mode=placebo_mode, estimators=estimators,
        programme_start=args.programme_start,
        studies=[s.strip() for s in args.studies.split(",")] if args.studies else None,
        n_placebo_draws=args.n_placebo_draws,
        n_placebo_clusters=args.n_placebo_clusters,
        engine=engine, write_db=not args.no_write_db,
    )
    log.info("=" * 70)
    log.info("GOTOWE w %.1f min", (time.time() - t0) / 60)
    cols = [c for c in ["model_id", "target", "arm", "att",
                        "placebo_spatial_att_absmax",
                        "placebo_spatial_share_significant", "p_spatial",
                        "verdict", "verdict_detail"]
            if c in out["summary"].columns]
    log.info("\n%s", out["summary"][cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
