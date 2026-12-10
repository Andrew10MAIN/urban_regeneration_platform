"""
ILP Optimization — spatial block selection under budget constraints.

Replicates the "Optimization – budget scenarios (parallel)" section of
optimization_experimenting.ipynb.

Steps:
  1. Read uplifts, models, costs, urban_blocks from DB
  2. Restrict to the target variables configured for this run; pick the latest
     model per target; determine the minimum common block set
  3. Check statistical significance of uplifts per (model, treatment)
  4. Filter untreated blocks; build the uplift matrix for significant pairs
  5. Weight each uplift column (per target_variable + treatment); optionally
     rescale the weights of the significant columns so that they sum to 1
  6. Solve one PuLP CBC ILP per budget scenario, n_jobs at a time
  7. Benchmark every solved scenario against n_random_draws random allocations
     of the same budget, generated under the same spatial constraints
  8. Return uplifts_final (all scenarios), summary (incl. the real objective
     function value), weights_df in long format and totals_df (optimised vs
     random uplift totals)

The ILP itself is unchanged: maximize the weighted uplift of directly treated
blocks plus the weighted spillover uplift of their neighbours, subject to a
budget constraint and a single-commodity-flow connectivity constraint.
"""

from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import geopandas as gpd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.ml.config import OptimizationConfig

log = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    uplifts_final: pd.DataFrame       # → results.uplifts_optimization
    summary: pd.DataFrame             # → results.optimization_summary
    weights_df: pd.DataFrame          # → results.optimization_weights_setup
    totals_df: pd.DataFrame           # → results.total_optimized_uplifts
    selection_df: pd.DataFrame        # → results.optimization_selection


def _calculate_effect_significance(df: pd.DataFrame, columns_list: list[str]) -> pd.DataFrame:
    """ATT + 95% CI significance test per column. Matches notebook function."""
    output = []
    for col in columns_list:
        series = df[col].dropna()
        att = series.mean()
        se  = series.std(ddof=1) / np.sqrt(len(series))
        ci_low  = att - 1.96 * se
        ci_high = att + 1.96 * se
        output.append({
            "model":          col,
            "ci_low":         ci_low,
            "att":            att,
            "ci_high":        ci_high,
            "is_significant": (ci_low > 0) or (ci_high < 0),
        })
    return pd.DataFrame(output)


# Two blocks count as rook neighbours when the line they share is at least this
# long (metres). Guards against slivers where digitised boundaries overlap by a
# numerically irrelevant amount instead of meeting along a real edge.
ROOK_MIN_SHARED_EDGE_M = 0.01


def _build_neighborhood(
    gdf: gpd.GeoDataFrame,
    criterion: str = "rook",
) -> dict[int, list[int]]:
    """
    Build adjacency dict {row_index: [neighbor_row_indices]}.

    criterion:
      "queen" — blocks are neighbours when their boundaries touch at all,
                a single shared corner point included
      "rook"  — blocks are neighbours only when they share a boundary segment
                of positive length, i.e. a common edge

    The distinction matters for the connectivity constraint: under queen a
    selected area may be joined only at a corner, which is not a contiguous
    area on the ground.
    """
    criterion = criterion.lower()
    if criterion not in {"rook", "queen"}:
        raise ValueError(f"proximity_criterion='{criterion}' — expected 'rook' or 'queen'")

    n = len(gdf)
    geoms = gdf.geometry.to_list()

    # Candidate pairs: anything whose boundaries meet. Rook is a subset of queen,
    # so both criteria start here.
    sj = gpd.sjoin(
        gdf[["geometry"]],
        gdf[["geometry"]],
        predicate="touches",
        how="inner",
    )

    neigh: dict[int, list[int]] = {i: [] for i in range(n)}
    rejected = 0
    for i, j in zip(sj.index, sj["index_right"]):
        i, j = int(i), int(j)
        if i == j:
            continue
        if criterion == "rook":
            shared = geoms[i].intersection(geoms[j])
            if shared.is_empty or shared.length < ROOK_MIN_SHARED_EDGE_M:
                rejected += 1          # contact at a corner only
                continue
        neigh[i].append(j)
    neigh = {i: sorted(set(v)) for i, v in neigh.items()}

    arcs = sum(len(v) for v in neigh.values())
    isolated = sum(1 for i in range(n) if not neigh[i])
    log.info(
        "Neighborhood (%s): %d blocks | %d arcs | %d isolated%s",
        criterion, n, arcs, isolated,
        f" | {rejected} corner-only contacts dropped" if criterion == "rook" else "",
    )
    if isolated:
        log.warning(
            "%d block(s) have no %s neighbour — they can only be selected as a "
            "single-block cluster.", isolated, criterion,
        )
    return neigh


def _resolve_weights(
    uplift_cols: list[str],
    configured: dict[str, float],
    normalize: bool,
) -> dict[str, float]:
    """
    Map each uplift column that survived the significance test to its weight.

    Columns absent from the config default to 1.0. When normalize is True the
    weights are divided by their sum, so the weights of the columns actually
    entering the objective add up to 1.
    """
    raw: dict[str, float] = {}
    for col in uplift_cols:
        if col in configured:
            raw[col] = float(configured[col])
        else:
            log.warning("No weight configured for uplift column %s — using 1.0", col)
            raw[col] = 1.0

    if not normalize:
        return raw

    total = sum(raw.values())
    if total <= 0:
        log.warning("Sum of weights is %s — skipping normalization", total)
        return raw

    normalized = {col: w / total for col, w in raw.items()}
    log.info(
        "Weights normalized by %.4f: %s",
        total,
        {c: round(w, 6) for c, w in normalized.items()},
    )
    return normalized


def _solve_scenario(
    cost_limit: float,
    opt_id: str,
    a: np.ndarray,
    b: np.ndarray,
    cost: np.ndarray,
    neigh: dict[int, list[int]],
    arcs: list[tuple[int, int]],
    n: int,
    n_clusters: int,
    spill_on_treated: bool,
    time_limit: int,
    neigh_spill: dict[int, list[int]] | None = None,
    warm_start: dict[str, float] | None = None,
) -> dict:
    """
    Solve the MILP for a single budget limit.

    Two neighbourhoods are used, because contiguity and spillover are not the
    same relation:

      neigh       — drives the connectivity constraint, i.e. which blocks may
                    be joined into the directly treated cluster. Normally rook:
                    a shared edge is required, a shared corner is not enough to
                    call two blocks one contiguous area.
      neigh_spill — drives the spillover constraint, i.e. which blocks pick up
                    an indirect effect from a treated neighbour. Normally
                    queen: an effect crosses a corner just as it crosses an
                    edge. Defaults to neigh when not given.

    warm_start is a {variable_name: value} map from an earlier solve. Because
    the budget only ever grows along the ladder and no other constraint
    changes, a solution feasible at a smaller budget stays feasible here, so it
    can be handed to CBC as a MIP start: the solver begins from it rather than
    from nothing and can only improve on it.

    Module-level and self-contained so joblib's loky backend can ship it to a
    worker process. CBC is an external process, so threads=... is deliberately
    not passed (the bundled CBC fails on it under Windows).
    """
    import pulp
    import numpy as np  # re-imported: runs in a separate process

    if neigh_spill is None:
        neigh_spill = neigh

    prob = pulp.LpProblem(f"revitalization_{opt_id}", pulp.LpMaximize)

    x = pulp.LpVariable.dicts("x", range(n), cat="Binary")   # directly treated
    y = pulp.LpVariable.dicts("y", range(n), cat="Binary")   # has >=1 treated neighbour
    r = pulp.LpVariable.dicts("r", range(n), cat="Binary")   # cluster root
    f = pulp.LpVariable.dicts("f", arcs, lowBound=0)         # flow
    s = pulp.LpVariable.dicts("s", range(n), lowBound=0)     # supply at root

    # Objective
    prob += (
        pulp.lpSum(a[i] * x[i] for i in range(n)) +
        pulp.lpSum(b[i] * y[i] for i in range(n))
    )

    # Budget (direct treatment cost only)
    prob += pulp.lpSum(cost[i] * x[i] for i in range(n)) <= cost_limit, "budget"

    # Spillover: y_i = 1 only if at least one neighbour is treated.
    # Uses neigh_spill (queen), so a block touching a treated block at a corner
    # still receives the indirect effect.
    BIG = n
    for i in range(n):
        if neigh_spill[i]:
            prob += y[i] <= pulp.lpSum(x[j] for j in neigh_spill[i]), f"spill_{i}"
        else:
            prob += y[i] == 0, f"spill_{i}"
        if not spill_on_treated:
            prob += y[i] + x[i] <= 1, f"nodouble_{i}"

    # Connectivity: single-commodity flow.
    #
    # BIG caps the flow on an arc and the supply at a root. The obvious choice
    # is n, but n is a terrible bound: with the cheapest blocks first, a budget
    # can only ever pay for max_k of them, and max_k is far below n. A loose
    # big-M makes the LP relaxation nearly useless — a fractional x of 1/n
    # already licenses a full unit of flow, hence a full unit of y and of
    # objective — so CBC gets a hopeless upper bound and branches forever.
    #
    # This matters most when the direct-effect vector a is all zeros, which is
    # what the placebo test leaves when only a spillover uplift survives. Then
    # nothing in the objective acts on x directly and the whole bound hangs on
    # how tightly y is tied to x. Measured on an 81-block grid with a = 0 and a
    # 60 s limit: with BIG = n, CBC found no integer solution at all; with the
    # bound below it solved to optimality.
    sorted_costs = np.sort(np.asarray(cost, dtype=float))
    max_k = int(np.searchsorted(np.cumsum(sorted_costs), cost_limit, side="right"))
    max_k = max(1, min(n, max_k))
    BIG = max_k

    # The same bound as an explicit cut. Redundant for feasibility — the budget
    # constraint already implies it — but it tightens the relaxation, because
    # the LP can otherwise buy fractions of many blocks at once.
    prob += pulp.lpSum(x[i] for i in range(n)) <= max_k, "max_cardinality"

    for i in range(n):
        inflow  = pulp.lpSum(f[(j, i)] for j in neigh[i])
        outflow = pulp.lpSum(f[(i, j)] for j in neigh[i])
        prob += inflow + s[i] - outflow == x[i], f"flow_{i}"
        prob += s[i] <= BIG * r[i], f"supply_{i}"
        prob += r[i] <= x[i], f"root_sel_{i}"

    for (i, j) in arcs:
        prob += f[(i, j)] <= BIG * x[i], f"cap_i_{i}_{j}"
        prob += f[(i, j)] <= BIG * x[j], f"cap_j_{i}_{j}"

    prob += pulp.lpSum(r[i] for i in range(n)) == n_clusters, "n_roots"

    used_warm_start = False
    if warm_start:
        # The whole variable vector is replayed, flow and supply included — a
        # partial start would leave CBC to repair the flow itself.
        for var in prob.variables():
            value = warm_start.get(var.name)
            if value is not None:
                var.setInitialValue(float(value))
        used_warm_start = True

    prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit,
                                 warmStart=used_warm_start))

    solver_status   = pulp.LpStatus[prob.status]
    solution_status = pulp.LpSolution[prob.sol_status]

    # A run that hits the time limit before finding any integer solution still
    # leaves fractional values on the variables. Rounding those would produce a
    # selection that violates the budget, so such a run is reported as a
    # failure rather than as a result.
    has_integer_solution = prob.sol_status in (
        pulp.LpSolutionOptimal,
        pulp.LpSolutionIntegerFeasible,
    )

    empty = np.zeros(n, dtype=bool)
    if not has_integer_solution:
        return {
            "optimization_id": opt_id,
            "cost_limit":      float(cost_limit),
            "solver_status":   solver_status,
            "solution_status": solution_status,
            "objective":       None,
            "sel":             empty,
            "spil":            empty.copy(),
            "warm_started":    used_warm_start,
            "vector":          None,
        }

    raw_x = np.array([x[i].value() if x[i].value() is not None else 0.0
                      for i in range(n)], dtype=float)
    raw_y = np.array([y[i].value() if y[i].value() is not None else 0.0
                      for i in range(n)], dtype=float)

    sel  = np.round(raw_x).astype(bool)
    spil = np.round(raw_y).astype(bool)

    # Czy to naprawde rozwiazanie calkowitoliczbowe.
    #
    # prob.sol_status potrafi zglosic rozwiazanie calkowite dla punktu, ktory
    # calkowity nie jest — widzielismy "Optimal" na solve'ach konczacych sie
    # dokladnie na limicie czasu. Zaokraglenie ulamkowego y w gore dodaje wtedy
    # bloki, ktorych funkcja celu liczyla tylko czesciowo, i zapisany zbior
    # przestaje odpowiadac zgloszonej wartosci. Zabezpieczenie budzetowe tego
    # nie widzi, bo budzet zalezy wylacznie od x.
    #
    # Taki solve jest odrzucany jak kazdy nieudany, a NIE przerywa calego
    # przebiegu: drabina ma wtedy poprzednie rozwiazanie jako kandydata i
    # zamiast tracic kilka godzin pracy, traci jeden krok.
    fractionality = max(
        float(np.abs(raw_x - np.round(raw_x)).max()) if n else 0.0,
        float(np.abs(raw_y - np.round(raw_y)).max()) if n else 0.0,
    )
    objective = pulp.value(prob.objective)
    recomputed = float(np.asarray(a)[sel].sum() + np.asarray(b)[spil].sum())
    mismatch = (abs(recomputed - objective)
                if objective is not None else float("inf"))

    if fractionality > 1e-6 or mismatch > 1e-6:
        return {
            "optimization_id": opt_id,
            "cost_limit":      float(cost_limit),
            "solver_status":   solver_status,
            "solution_status": (
                f"Rejected: fractional={fractionality:.2e}, "
                f"objective {recomputed:.6f} vs {objective}"
                if objective is not None
                else f"Rejected: fractional={fractionality:.2e}, no objective"),
            "objective":       None,
            "sel":             empty,
            "spil":            empty.copy(),
            "warm_started":    used_warm_start,
            "vector":          None,
        }

    # Safety net: the budget must hold for the rounded selection as well.
    cost_used = float(np.asarray(cost)[sel].sum())
    if cost_used > float(cost_limit) + 1e-6:
        return {
            "optimization_id": opt_id,
            "cost_limit":      float(cost_limit),
            "solver_status":   solver_status,
            "solution_status": f"Rejected: cost {cost_used:.0f} over budget",
            "objective":       None,
            "sel":             empty,
            "spil":            empty.copy(),
            "warm_started":    used_warm_start,
            "vector":          None,
        }

    return {
        "optimization_id": opt_id,
        "cost_limit":      float(cost_limit),
        "solver_status":   solver_status,
        "solution_status": solution_status,
        # Wartosc przeliczona z rozwiazania calkowitego, nie ta od solvera.
        # Oba przeszly powyzej kontrole zgodnosci, wiec sa rowne, ale do bazy
        # trafia ta, ktora da sie odtworzyc z zapisanych blokow.
        "objective":       float(recomputed),
        "sel":             sel,
        "spil":            spil & ~sel,
        "warm_started":    used_warm_start,
        # full variable vector, so this solution can seed the next budget step
        "vector":          {v.name: v.varValue for v in prob.variables()
                            if v.varValue is not None},
    }


def _induce_spillover(
    sel: np.ndarray,
    neigh_spill: dict[int, list[int]],
) -> np.ndarray:
    """
    Blocks that pick up an indirect effect from a selected neighbour.

    Mirrors what the ILP reports: the ring is everything the spillover
    neighbourhood reaches, minus the directly treated blocks themselves. A
    treated block may also be a spillover recipient inside the model when
    spill_on_treated is on, but its indirect uplift is never attributed to the
    ring, so it is excluded here exactly as in _solve_scenario.
    """
    reach = np.zeros_like(sel)
    for i in np.flatnonzero(sel):
        for j in neigh_spill[i]:
            reach[j] = True
    return reach & ~sel


def _random_contiguous_selection(
    rng: np.random.Generator,
    cost: np.ndarray,
    neigh: dict[int, list[int]],
    cost_limit: float,
    n_clusters: int,
) -> np.ndarray:
    """
    One random allocation of the budget, under the ILP's spatial constraints.

    n_clusters seed blocks are drawn at random, then the selection grows
    breadth-first: at every step the candidates are the not-yet-selected
    neighbours of the current selection whose cost still fits the remaining
    budget, and one of them is drawn uniformly. Growth stops when no
    neighbouring block fits any more, which makes the allocation budget-tight —
    the same property the ILP solution has, since spare budget would always be
    spent on another block with a positive uplift.

    Candidates adjacent to two different clusters are skipped. Were they
    allowed, two clusters would fuse and the draw would realise fewer
    components than the ILP is required to produce, so the comparison would no
    longer hold the geometry fixed.

    Uses the contiguity neighbourhood (rook by default), not the spillover one,
    for the same reason the ILP does: a shared corner does not make two blocks
    one area on the ground.
    """
    n = len(cost)
    sel = np.zeros(n, dtype=bool)
    label = np.full(n, -1, dtype=np.int64)
    remaining = float(cost_limit)

    # Seeds. Each is placed in turn against the budget left by the previous
    # ones, so a tight budget simply yields fewer clusters instead of an
    # over-budget allocation.
    for k in range(max(1, n_clusters)):
        cand = np.flatnonzero((~sel) & (cost <= remaining))
        if k:
            cand = np.array(
                [i for i in cand if not any(label[j] >= 0 for j in neigh[i])],
                dtype=np.int64,
            )
        if cand.size == 0:
            break
        seed = int(cand[rng.integers(cand.size)])
        sel[seed] = True
        label[seed] = k
        remaining -= float(cost[seed])

    if not sel.any():
        return sel

    # Incremental frontier: the unselected blocks adjacent to the selection.
    # Rebuilding it from scratch each step would make the draw quadratic in the
    # number of selected blocks for no gain.
    frontier: set[int] = set()
    for i in np.flatnonzero(sel):
        frontier.update(j for j in neigh[i] if not sel[j])

    while frontier:
        viable: list[int] = []
        attach: dict[int, int] = {}
        for j in frontier:
            if cost[j] > remaining:
                continue
            touching = {int(label[i]) for i in neigh[j] if sel[i]}
            if len(touching) != 1:
                continue          # bridges two clusters, or touches none
            viable.append(j)
            attach[j] = touching.pop()
        if not viable:
            break

        pick = viable[int(rng.integers(len(viable)))]
        sel[pick] = True
        label[pick] = attach[pick]
        remaining -= float(cost[pick])
        frontier.discard(pick)
        frontier.update(j for j in neigh[pick] if not sel[j])

    return sel


def _uplift_sums(
    sel: np.ndarray,
    spil: np.ndarray,
    U_raw: pd.DataFrame,
    direct_cols: list[str],
    indirect_cols: list[str],
) -> dict[tuple[str, str], float]:
    """
    Raw uplift totals of one allocation, keyed by (uplift column, treatment).

    Raw means before the sign-preserving rescaling and before the weights: the
    objective function value is a weighted index on an arbitrary scale, while
    these sums stay in the units of the outcome variable and can be read as
    "how much of this outcome the programme buys".
    """
    out: dict[tuple[str, str], float] = {}
    for col in direct_cols:
        out[(col, "d1nq")] = float(U_raw[col].values[sel].sum())
    for col in indirect_cols:
        out[(col, "1nq")] = float(U_raw[col].values[spil].sum())
    return out


def _random_benchmark(
    config: OptimizationConfig,
    scenario_results: list[dict],
    U_raw: pd.DataFrame,
    direct_cols: list[str],
    indirect_cols: list[str],
    cost: np.ndarray,
    neigh: dict[int, list[int]],
    neigh_spill: dict[int, list[int]],
    target_to_model: dict[str, str],
) -> pd.DataFrame:
    """
    Totals of the optimised allocation against a random allocation of the same
    budget — one row per (scenario, model, treatment).

    For every budget scenario the optimiser solved, n_random_draws random
    allocations are generated under the identical constraints (same candidate
    blocks, same costs, same budget, same contiguity criterion, same cluster
    count, same spillover reach) and their uplift totals averaged. The only
    difference between the two columns is therefore how the blocks were picked:
    by predicted uplift, or at random. That isolates what the optimisation
    itself contributes, as opposed to what simply spending the money on some
    contiguous part of the city would have delivered.

    Runs in-process straight after the ladder: a draw is a breadth-first walk
    over a few hundred blocks, so the whole benchmark costs seconds against
    minutes per ILP solve, and shipping the neighbourhood dicts to worker
    processes would cost more than it saves.
    """
    if config.n_random_draws <= 0:
        log.info("n_random_draws=0 — random benchmark skipped")
        return pd.DataFrame(
            columns=["optimization_id", "model_id", "treatment",
                     "uplift_sum_optimized", "uplift_sum_random"]
        )

    rng = np.random.default_rng(config.random_seed)
    n_draws = int(config.n_random_draws)
    rows: list[dict] = []
    diag: list[tuple[str, int, float, int, float]] = []

    for res_k in scenario_results:
        opt_id = res_k["optimization_id"]
        limit = float(res_k["cost_limit"])

        optimized = _uplift_sums(
            res_k["sel"], res_k["spil"], U_raw, direct_cols, indirect_cols,
        )

        # A scenario that found no integer solution has an all-False selection.
        # Its optimised totals are zero, which is not a result, so the random
        # column is left empty rather than inviting a comparison with nothing.
        solved = res_k["objective"] is not None

        totals: dict[tuple[str, str], float] = {k: 0.0 for k in optimized}
        n_blocks_sum = 0
        cost_used_sum = 0.0
        if solved:
            for _ in range(n_draws):
                sel_r = _random_contiguous_selection(
                    rng, cost, neigh, limit, config.n_clusters,
                )
                spil_r = _induce_spillover(sel_r, neigh_spill)
                for key, value in _uplift_sums(
                    sel_r, spil_r, U_raw, direct_cols, indirect_cols,
                ).items():
                    totals[key] += value
                n_blocks_sum += int(sel_r.sum())
                cost_used_sum += float(cost[sel_r].sum())

            diag.append((
                opt_id,
                int(res_k["sel"].sum()), float(cost[res_k["sel"]].sum()),
                round(n_blocks_sum / n_draws), cost_used_sum / n_draws,
            ))

        for (col, treatment), opt_value in optimized.items():
            target = col[:-5] if treatment == "d1nq" else col[:-4]
            rows.append({
                "optimization_id":      opt_id,
                "model_id":             target_to_model[target],
                "treatment":            treatment,
                "uplift_sum_optimized": opt_value if solved else None,
                "uplift_sum_random":    (totals[(col, treatment)] / n_draws)
                                        if solved else None,
            })

    if diag:
        log.info(
            "Random benchmark — %d draws per scenario, budget-tight and "
            "contiguous (%s, %d cluster(s)):",
            n_draws, config.proximity_criterion, config.n_clusters,
        )
        log.info("  %-15s %-26s %-26s", "scenario", "optimised", "random (mean)")
        for opt_id, n_opt, c_opt, n_rnd, c_rnd in diag:
            log.info(
                "  %-15s %4d blocks / %12.0f  %4d blocks / %12.0f",
                opt_id, n_opt, c_opt, n_rnd, c_rnd,
            )

    totals_df = pd.DataFrame(rows)
    log.info("total_optimized_uplifts: %d row(s)", len(totals_df))
    return totals_df


def _counted_ring(sel: np.ndarray, b: np.ndarray,
                  neigh_spill: dict[int, list[int]],
                  spill_on_treated: bool) -> np.ndarray:
    """
    Pierscien tak, jak liczy go funkcja celu przy zadanym wyborze.

    Zmienna y jest w modelu ograniczona z gory przez obecnosc leczonego
    sasiada, ale poza tym swobodna — solver ustawia ja na 1 tylko tam, gdzie
    uplift jest dodatni, bo ujemny obnizylby cel. Odwzorowanie tego tutaj jest
    konieczne: inaczej wycena zachlanna liczylaby bloki, ktorych ILP nie liczy,
    i obie wartosci nie bylyby porownywalne.
    """
    reach = np.zeros_like(sel)
    for i in np.flatnonzero(sel):
        for j in neigh_spill[i]:
            reach[j] = True
    y = reach & (b > 0)
    if not spill_on_treated:
        y = y & ~sel
    return y


def _objective_value(sel: np.ndarray, a: np.ndarray, b: np.ndarray,
                     neigh_spill: dict[int, list[int]],
                     spill_on_treated: bool) -> float:
    """Wartosc funkcji celu dla gotowego wyboru — ta sama definicja co w ILP."""
    y = _counted_ring(sel, b, neigh_spill, spill_on_treated)
    return float(np.asarray(a)[sel].sum() + np.asarray(b)[y].sum())


def _greedy_scenario(cost_limit: float, opt_id: str, a: np.ndarray, b: np.ndarray,
                     cost: np.ndarray, neigh: dict[int, list[int]],
                     arcs, n: int, n_clusters: int, spill_on_treated: bool,
                     time_limit: int, neigh_spill=None, warm_start=None) -> dict:
    """
    Rozwiazanie zachlanne: dopuszczalne z konstrukcji, liczone w ulamku sekundy.

    Po co, skoro jest solver. Przy 224 kandydatach CBC z limitem 60 s nie
    znajdowal rozwiazania calkowitoliczbowego w dwoch scenariuszach na trzy —
    oddawal pustke, a scenariusz zostawal bez wyniku. Kandydat zachlanny jest
    zawsze dostepny, wiec zaden budzet nie zostaje bez planu, a drabina ma od
    czego zaczac, gdy pierwszy krok nie zdazy.

    To NIE jest przyblizenie zastepujace optymalizacje: wchodzi do drabiny jako
    jeden z kandydatow i wygrywa tylko wtedy, gdy jest lepszy od tego, co
    znalazl solver. Zwykle przegrywa, co jest poprawnym stanem rzeczy.

    Procedura: od najlepszego dopuszczalnego ziarna, w kazdym kroku dolaczany
    jest sasiad o najwiekszym przyroscie funkcji celu na zlotowke; gdy zaden
    przyrost nie jest dodatni, brany jest najtanszy sasiad poprawiajacy cel.
    Rosniecie konczy sie, gdy zaden sasiad nie miesci sie w budzecie.
    """
    if neigh_spill is None:
        neigh_spill = neigh

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    cost = np.asarray(cost, dtype=float)

    sel = np.zeros(n, dtype=bool)
    label = np.full(n, -1, dtype=np.int64)
    remaining = float(cost_limit)

    def gain(mask_with: np.ndarray, base: float) -> float:
        return _objective_value(mask_with, a, b, neigh_spill, spill_on_treated) - base

    # Ziarna: dla kazdego klastra najlepszy pojedynczy blok, ktory sie miesci.
    for k in range(max(1, n_clusters)):
        best, best_score = -1, -np.inf
        for i in range(n):
            if sel[i] or cost[i] > remaining:
                continue
            if k and any(label[j] >= 0 for j in neigh[i]):
                continue
            trial = sel.copy()
            trial[i] = True
            score = gain(trial, _objective_value(sel, a, b, neigh_spill, spill_on_treated))
            score = score / max(cost[i], 1.0)
            if score > best_score:
                best, best_score = i, score
        if best < 0:
            break
        sel[best] = True
        label[best] = k
        remaining -= cost[best]

    if not sel.any():
        empty = np.zeros(n, dtype=bool)
        return {
            "optimization_id": opt_id, "cost_limit": float(cost_limit),
            "solver_status": "Greedy", "solution_status": "Greedy: no affordable block",
            "objective": None, "sel": empty, "spil": empty.copy(),
            "warm_started": False, "vector": None,
        }

    frontier = {j for i in np.flatnonzero(sel) for j in neigh[i] if not sel[j]}
    while frontier:
        base = _objective_value(sel, a, b, neigh_spill, spill_on_treated)
        best, best_score, best_gain = -1, -np.inf, 0.0
        for j in frontier:
            if cost[j] > remaining:
                continue
            touching = {int(label[i]) for i in neigh[j] if sel[i]}
            if len(touching) != 1:
                continue
            trial = sel.copy()
            trial[j] = True
            g = gain(trial, base)
            score = g / max(cost[j], 1.0)
            if score > best_score:
                best, best_score, best_gain = j, score, g
        if best < 0:
            break
        attach = {int(label[i]) for i in neigh[best] if sel[i]}.pop()
        sel[best] = True
        label[best] = attach
        remaining -= cost[best]
        frontier.discard(best)
        frontier.update(j for j in neigh[best] if not sel[j])

    objective = _objective_value(sel, a, b, neigh_spill, spill_on_treated)
    spil = _counted_ring(sel, b, neigh_spill, spill_on_treated) & ~sel
    return {
        "optimization_id": opt_id,
        "cost_limit": float(cost_limit),
        "solver_status": "Greedy",
        "solution_status": "Greedy: feasible construction",
        "objective": float(objective),
        "sel": sel,
        "spil": spil,
        "warm_started": False,
        # Bez wektora zmiennych: rozwiazanie zachlanne nie niesie przeplywu ani
        # korzeni, wiec nie nadaje sie na cieply start dla CBC.
        "vector": None,
    }


def _objective_of(result: dict | None) -> float:
    """Objective of a solve, with a failed or missing solve ranked last."""
    if result is None or result.get("objective") is None:
        return float("-inf")
    return float(result["objective"])


def _run_ladder(config: OptimizationConfig, solve_args: dict,
                budget_limits: list[float], opt_ids: list[str]) -> list[dict]:
    """
    Sequential ladder over the budget range.

    Step 1 solves the smallest budget from scratch; its solution becomes the
    incumbent. Every later step runs two solves in parallel at the next budget
    — one seeded with the incumbent, one from scratch — and the incumbent
    itself is carried forward as a third candidate, since it remains feasible
    once the budget grows. The best of the three becomes the new incumbent.

    This is what makes the objective non-decreasing in the budget. In the plain
    parallel sweep every scenario started cold, so a harder instance could end
    the time limit on a worse feasible solution than a smaller budget had
    found, and the curve dipped. Here a step can never report less than the
    previous one, because the previous solution is always among the candidates.
    """
    from joblib import Parallel, delayed

    n_workers = max(1, min(2, config.n_jobs))
    results: list[dict] = []
    incumbent: dict | None = None
    # Wektor zmiennych do ciepłego startu trzymany ODDZIELNIE od najlepszego
    # rozwiazania. Zwyciezca kroku bywa kandydatem zachlannym, ktory nie niesie
    # przeplywu ani korzeni, wiec nie nadaje sie na start dla CBC. Gdyby warm
    # start szedl z incumbenta, pierwszy wygrany krok zachlanny odcinalby
    # solverowi ciepły start do konca przebiegu — a to on sprawia, ze CBC w
    # ogole cokolwiek znajduje na tym sformulowaniu.
    warm_vector: dict | None = None

    for step, (limit, opt_id) in enumerate(zip(budget_limits, opt_ids), start=1):
        branches: list[tuple[str, dict | None]] = []
        if warm_vector is not None:
            branches.append(("warm", warm_vector))
        branches.append(("cold", None))

        log.info(
            "--- step %d/%d  %s  budget %s  (%s)",
            step, len(budget_limits), opt_id, f"{limit:,.0f}",
            " + ".join(tag for tag, _ in branches),
        )

        solved = Parallel(n_jobs=min(len(branches), n_workers), backend="loky")(
            delayed(_solve_scenario)(
                limit, f"{opt_id}_{tag}", **solve_args,
                time_limit=config.time_limit, warm_start=vector,
            )
            for tag, vector in branches
        )
        candidates = list(zip([tag for tag, _ in branches], solved))

        # Kandydat zachlanny: dopuszczalny z konstrukcji, liczony w ulamku
        # sekundy. Gwarantuje, ze krok ma wynik nawet wtedy, gdy CBC nie zdazy
        # znalezc nic — a przy 224 kandydatach i krotkim limicie to sie zdarza.
        greedy = _greedy_scenario(limit, f"{opt_id}_greedy", **solve_args,
                                  time_limit=config.time_limit)
        candidates.append(("greedy", greedy))

        if incumbent is not None:
            carried = dict(incumbent)
            carried.update(
                cost_limit=float(limit),
                solver_status="CarriedForward",
                solution_status="Previous step reused",
                warm_started=False,
            )
            candidates.append(("carried", carried))

        for tag, res in candidates:
            log.info(
                "      %-8s objective=%s  direct=%d  spillover=%d  %s",
                tag,
                "n/a" if res["objective"] is None else f"{res['objective']:.4f}",
                int(res["sel"].sum()), int(res["spil"].sum()),
                res["solver_status"],
            )

        best_tag, best = max(candidates, key=lambda c: _objective_of(c[1]))
        best = dict(best)
        best["optimization_id"] = opt_id
        best["cost_limit"] = float(limit)

        if _objective_of(best) == float("-inf"):
            # No branch produced an integer solution within the time limit.
            best["branch"] = "failed"
            log.warning(
                "      -> no branch found an integer solution at %s; "
                "raise time_limit if this repeats", f"{limit:,.0f}",
            )
        else:
            best["branch"] = best_tag
            log.info("      -> kept '%s'", best_tag)

        results.append(best)
        # Incumbent do przeniesienia: najlepsze rozwiazanie, niezaleznie od
        # tego, skad pochodzi — takze zachlanne.
        if best.get("objective") is not None:
            incumbent = best
        # Wektor do ciepłego startu: najswiezszy, jaki zwrocil CBC. Krok
        # wygrany zachlannie go nie unieważnia.
        for _, res in candidates:
            if res.get("vector") and res.get("objective") is not None:
                warm_vector = res["vector"]

    return results


def run(config: OptimizationConfig, engine: Engine) -> OptimizationResult:
    """
    Full optimization sweep matching optimization_experimenting.ipynb.
    Reads from DB (CF uplifts + RF costs must already be saved).
    """
    log.info("=== Optimization sweep: %s ===", config.opt_id_start)

    # ── 1. Load data from DB ──────────────────────────────────────────────────
    log.info("Loading data from DB...")
    uplifts_df       = pd.read_sql("SELECT * FROM results.uplifts",    engine)
    models_df        = pd.read_sql("SELECT * FROM results.models",     engine)
    pred_prices_df   = pd.read_sql(
        text("SELECT block_id, costs FROM results.predicted_reg_prices "
             "WHERE model_id = :rf_model_id"),
        engine, params={"rf_model_id": config.rf_model_id},
    )
    urban_blocks_ng  = pd.read_sql("SELECT * FROM core.urban_blocks", engine)
    urban_blocks_gdf = gpd.read_postgis(
        "SELECT block_id, geometry FROM core.urban_blocks_geom",
        engine, geom_col="geometry",
    )

    if pred_prices_df.empty:
        raise RuntimeError(
            f"No cost predictions found for rf_model_id='{config.rf_model_id}'. "
            "Run the RF cost pipeline first."
        )

    # ── 2. Latest CF model per configured target variable ────────────────────
    cf_models = models_df[models_df["model_id"].str.startswith("CF")].copy()
    if config.target_variables:
        cf_models = cf_models[cf_models["target_id"].isin(config.target_variables)].copy()
        missing = set(config.target_variables) - set(cf_models["target_id"])
        if missing:
            raise RuntimeError(
                f"No CF model in results.models for target variable(s): {sorted(missing)}. "
                "Train the CF models first."
            )
    log.info("Target variables used: %s", cf_models["target_id"].unique().tolist())

    models_dict: dict[str, str] = (
        cf_models
        .sort_values("run_at")
        .drop_duplicates("target_id", keep="last")
        .set_index("model_id")["target_id"]
        .to_dict()
    )
    list_of_models = list(models_dict.keys())
    target_to_model = {target: model for model, target in models_dict.items()}
    log.info("Using models: %s", models_dict)

    # ── 3. Common block set across all models ────────────────────────────────
    # Models may be estimated on different block sets (a target or confounder
    # with partial coverage narrows the sample — see data_loader). The
    # optimization has to run on blocks that every selected model scored,
    # otherwise the pivot below would turn a missing uplift into a zero one.
    sel_for_blocks = uplifts_df[uplifts_df["model_id"].isin(list_of_models)]
    if sel_for_blocks.empty:
        raise RuntimeError(
            "results.uplifts contains no rows for the selected models — "
            "train the CF models first."
        )

    per_model_blocks = {
        model_id: set(group["block_id"])
        for model_id, group in sel_for_blocks.groupby("model_id")
    }
    common_blocks = set.intersection(*per_model_blocks.values())

    log.info("Block coverage per model:")
    for model_id, ids in sorted(per_model_blocks.items()):
        log.info(
            "  %-16s %-28s %4d blocks  (%d outside the common set)",
            model_id, models_dict.get(model_id, "?"), len(ids), len(ids - common_blocks),
        )
    log.info("  %-45s %4d blocks  <- optimization runs on this set",
             "INTERSECTION", len(common_blocks))

    if not common_blocks:
        raise RuntimeError(
            "The selected models share no block_id: "
            + ", ".join(f"{m}: {len(b)}" for m, b in sorted(per_model_blocks.items()))
        )

    min_block_ids = sorted(common_blocks)

    # ── 4. Treated / untreated blocks at post_period ─────────────────────────
    post_period = int(cf_models["post_period"].max())
    post_ts = pd.Timestamp(f"{post_period}-01-01")

    ub_post = urban_blocks_ng[
        (urban_blocks_ng["year"] == post_ts) &
        (urban_blocks_ng["block_id"].isin(min_block_ids))
    ].reset_index(drop=True)

    urban_blocks_d1nq = ub_post[ub_post["treated_d1nq"] == 1]["block_id"].unique().tolist()
    urban_blocks_1nq  = ub_post[ub_post["treated_1nq"]  == 1]["block_id"].unique().tolist()
    untreated_ids     = ub_post[ub_post["treated_all"]   == 0]["block_id"].unique().tolist()
    log.info(
        "Treated d1nq: %d | 1nq: %d | untreated: %d",
        len(urban_blocks_d1nq), len(urban_blocks_1nq), len(untreated_ids),
    )

    # ── 5. Which (model, treatment) pairs may be used ────────────────────────
    #
    # The gate is the spatial placebo, not a significance test run here. An
    # uplift enters the objective only if a fake two-armed treatment placed in
    # the control area failed to reproduce it — that verdict is computed by
    # src/studies/run_studies.py and stored in results.att_estimates.
    #
    # Falling back to the old in-place dispersion test is possible, but it is a
    # weaker criterion: it asks whether block-level effects scatter away from
    # zero, not whether the design would have produced the same effect with no
    # programme at all.
    if config.significance_source == "att_estimates":
        att = pd.read_sql(
            text("SELECT model_id, target, treatment, att, verdict "
                 "FROM results.att_estimates"), engine)
        if att.empty:
            raise RuntimeError(
                "results.att_estimates jest pusta — uruchom najpierw "
                "src/studies/run_studies.py, zeby policzyc placebo.")

        att = att[att["model_id"].isin(list_of_models)].copy()
        missing = set(list_of_models) - set(att["model_id"])
        if missing:
            raise RuntimeError(
                f"Brak werdyktu placebo dla modeli {sorted(missing)}. "
                "Przelicz studies po tym, jak modele CF zostaly zapisane.")

        log.info("Placebo verdicts read from results.att_estimates:\n%s",
                 att[["model_id", "treatment", "att", "verdict"]].to_string(index=False))
        passed = att[att["verdict"] == "passes_placebo_test"]
        sign_upl = (passed[["model_id", "treatment", "att"]]
                    .rename(columns={"model_id": "model"})
                    .reset_index(drop=True))
        rejected = att[att["verdict"] != "passes_placebo_test"]
        if len(rejected):
            log.info("Excluded by the placebo test: %s",
                     [f"{r.model_id}/{r.treatment}" for r in rejected.itertuples()])
    else:
        sel_uplifts = uplifts_df[uplifts_df["model_id"].isin(list_of_models)]

        def _pivot_for_sig(block_ids, treatment):
            return (
                sel_uplifts[
                    (sel_uplifts["block_id"].isin(block_ids)) &
                    (sel_uplifts["treatment"] == treatment)
                ]
                .pivot(index="block_id", columns="model_id", values="uplift")
                .reset_index()
            )

        piv_d1nq = _pivot_for_sig(urban_blocks_d1nq, "d1nq")
        piv_1nq  = _pivot_for_sig(urban_blocks_1nq,  "1nq")

        sig_d1nq = _calculate_effect_significance(piv_d1nq, list_of_models)
        sig_d1nq["treatment"] = "d1nq"
        sig_1nq  = _calculate_effect_significance(piv_1nq,  list_of_models)
        sig_1nq["treatment"]  = "1nq"

        sign_upl = pd.concat([sig_d1nq, sig_1nq])[
            ["model", "treatment", "ci_low", "att", "ci_high", "is_significant"]
        ].reset_index(drop=True)
        sign_upl = sign_upl[sign_upl["is_significant"]].copy()
        log.info("Significant (model, treatment) pairs:\n%s",
                 sign_upl.to_string(index=False))

    if sign_upl.empty:
        raise RuntimeError(
            "Zadna para (model, ramie) nie przeszla kryterium — nie ma czego "
            "optymalizowac.")

    # ── 6. Build optimization input matrix ───────────────────────────────────
    untreated_uplifts = (
        uplifts_df[uplifts_df["block_id"].isin(untreated_ids)]
        .merge(sign_upl[["model", "treatment"]], left_on=["model_id", "treatment"],
               right_on=["model", "treatment"], how="inner")
        .drop(columns="model")
    )
    # Replace model_id with target_id for readable column names
    untreated_uplifts["model_id"] = untreated_uplifts["model_id"].replace(models_dict)

    uplifts_wide = (
        untreated_uplifts
        .assign(model_treatment=lambda df: df["model_id"] + "_" + df["treatment"])
        .pivot(index="block_id", columns="model_treatment", values="uplift")
        .reset_index()
    )
    uplifts_wide.columns.name = None

    # Every block in the matrix must have an uplift for every significant pair.
    # A gap here would be read as a zero uplift by the fillna below and would
    # quietly make that block look unattractive rather than unknown.
    value_cols = [c for c in uplifts_wide.columns if c != "block_id"]
    gaps = uplifts_wide[value_cols].isna()
    if gaps.any().any():
        missing = gaps.sum().loc[lambda s: s > 0].to_dict()
        raise RuntimeError(
            "Missing uplifts in the optimization matrix after restricting to the "
            f"common block set: {missing}. This should not happen — check "
            "results.uplifts for partially written models."
        )

    uplifts_for_opt = uplifts_wide.merge(
        pred_prices_df[["block_id", "costs"]], on="block_id", how="left"
    )
    uplifts_for_opt_gdf = urban_blocks_gdf[["block_id", "geometry"]].merge(
        uplifts_for_opt, on="block_id", how="right"
    ).copy()

    log.info("Optimization matrix: %d blocks × %d columns", *uplifts_for_opt_gdf.shape)

    gdf = uplifts_for_opt_gdf.reset_index(drop=True)
    n   = len(gdf)

    direct_cols   = [c for c in gdf.columns if c.endswith("_d1nq")]
    indirect_cols = [c for c in gdf.columns if c.endswith("_1nq") and not c.endswith("_d1nq")]
    log.info("Direct cols (%d): %s", len(direct_cols), direct_cols)
    log.info("Indirect cols (%d): %s", len(indirect_cols), indirect_cols)

    U = gdf[direct_cols + indirect_cols].astype(float).fillna(0.0)

    # Drop uplift columns with no variation across the candidate blocks. A model
    # that predicts the same effect everywhere carries no information about
    # which block to pick, and min-max normalization maps such a column to all
    # zeros — so keeping it would reserve weight for a column contributing
    # exactly nothing, diluting the models that do vary.
    spread = (U.max() - U.min()).abs()
    flat_cols = spread[spread <= 1e-12].index.tolist()
    if flat_cols:
        log.warning(
            "Uplift column(s) constant across all %d candidate blocks — excluded "
            "from the objective and from weight normalization: %s",
            len(U), flat_cols,
        )
        log.warning(
            "A constant CATE means the causal forest found no heterogeneity. Such "
            "a column says nothing about which block to treat — it would only add "
            "a flat per-block bonus and tilt the solution towards picking more "
            "blocks, which is an artefact of the degenerate fit, not evidence."
        )
        direct_cols   = [c for c in direct_cols   if c not in flat_cols]
        indirect_cols = [c for c in indirect_cols if c not in flat_cols]
        U = U.drop(columns=flat_cols)
        if not direct_cols and not indirect_cols:
            raise RuntimeError(
                "Every uplift column is constant across blocks — the objective "
                "function would be identically zero and the selection arbitrary."
            )

    # Kept before any rescaling: the totals reported in
    # results.total_optimized_uplifts are in the units of the outcome
    # variable, not on the index scale the objective function uses.
    U_raw = U.copy()

    if config.normalize:
        # Sign-preserving scaling: divide each column by its largest absolute
        # value, mapping it into [-1, 1] with zero fixed at zero. Uplift columns
        # become comparable in magnitude while a negative uplift stays negative
        # and therefore lowers the objective function.
        #
        # NOT min-max ((U - min) / (max - min)): that maps every column onto
        # [0, 1] regardless of sign, so an outcome the programme damages would
        # enter the objective as a gain.
        scale = U.abs().max()
        U = U / scale.replace(0, 1)
        log.info(
            "Uplift columns scaled by max|value| (sign preserved): %s",
            {c: round(float(v), 4) for c, v in scale.items()},
        )
        negatives = {c: int((U[c] < 0).sum()) for c in U.columns if (U[c] < 0).any()}
        if negatives:
            log.info(
                "Blocks with a negative (objective-lowering) uplift per column: %s",
                negatives,
            )

    # ── 7. Weights per uplift column, normalized over significant columns ────
    weights = _resolve_weights(
        direct_cols + indirect_cols,
        config.uplift_weights,
        config.normalize_weights,
    )

    a = np.zeros(n)
    for col in direct_cols:
        a += weights[col] * U[col].values

    b = np.zeros(n)
    for col in indirect_cols:
        b += weights[col] * U[col].values

    cost = gdf["costs"].astype(float).values
    if np.isnan(cost).any():
        n_nan = int(np.isnan(cost).sum())
        raise RuntimeError(
            f"{n_nan} block(s) in the optimization matrix have no RF cost prediction "
            f"for rf_model_id='{config.rf_model_id}'."
        )

    # Two neighbourhoods, because contiguity and spillover are different
    # relations: the directly treated blocks have to form one area joined along
    # edges, while the indirect effect also crosses a corner.
    log.info("Contiguity of the treated cluster:")
    neigh = _build_neighborhood(gdf, config.proximity_criterion)
    arcs  = [(i, j) for i in range(n) for j in neigh[i]]

    if config.spillover_criterion == config.proximity_criterion:
        neigh_spill = neigh
    else:
        log.info("Spillover reach:")
        neigh_spill = _build_neighborhood(gdf, config.spillover_criterion)

    extra_spill = sum(
        len(set(neigh_spill[i]) - set(neigh[i])) for i in range(n)
    )
    log.info(
        "Spillover reaches %d block pair(s) that are not contiguous "
        "(corner-only contacts)", extra_spill,
    )

    # ── 8. Budget sweep ───────────────────────────────────────────────────────
    budget_limits = config.budget_limits
    opt_ids       = config.opt_ids
    solve_args = dict(a=a, b=b, cost=cost, neigh=neigh, neigh_spill=neigh_spill,
                      arcs=arcs, n=n,
                      n_clusters=config.n_clusters,
                      spill_on_treated=config.spill_on_treated)

    log.info(
        "Solving %d ILP scenarios (n=%d, arcs=%d, contiguity=%s, spillover=%s) — "
        "%s, time_limit=%ds per solve",
        len(budget_limits), n, len(arcs),
        config.proximity_criterion, config.spillover_criterion,
        "sequential ladder" if config.sequential else f"parallel, n_jobs={config.n_jobs}",
        config.time_limit,
    )
    log.info(
        "Budget range: %s .. %s step %s",
        f"{budget_limits[0]:,.0f}",
        f"{budget_limits[-1]:,.0f}",
        f"{config.budget_step:,.0f}",
    )

    if config.sequential:
        scenario_results = _run_ladder(config, solve_args, budget_limits, opt_ids)
    else:
        from joblib import Parallel, delayed
        scenario_results = Parallel(n_jobs=config.n_jobs, backend="loky", verbose=5)(
            delayed(_solve_scenario)(
                cost_limit, opt_id, **solve_args, time_limit=config.time_limit,
            )
            for cost_limit, opt_id in zip(budget_limits, opt_ids)
        )
        for res_k in scenario_results:
            res_k["branch"] = "cold"

    for res_k in scenario_results:
        log.info(
            "  %s  budget=%12.0f  %-14s %-24s objective=%s  direct=%d  spillover=%d  [%s]",
            res_k["optimization_id"], res_k["cost_limit"],
            res_k["solver_status"], res_k["solution_status"],
            "n/a" if res_k["objective"] is None else f"{res_k['objective']:.4f}",
            int(res_k["sel"].sum()), int(res_k["spil"].sum()),
            res_k.get("branch", "?"),
        )

    objectives = [r["objective"] for r in scenario_results]
    drops = [
        (scenario_results[i]["optimization_id"], objectives[i], objectives[i + 1])
        for i in range(len(objectives) - 1)
        if objectives[i] is not None and objectives[i + 1] is not None
        and objectives[i + 1] < objectives[i] - 1e-9
    ]
    if drops:
        log.warning("Objective decreased on %d step(s) despite the ladder: %s",
                    len(drops), drops)
    else:
        log.info("Objective is non-decreasing across the whole budget range.")

    # ── 9. Assemble per-scenario uplift rows ─────────────────────────────────
    uplifts_tagged = uplifts_df.copy()
    uplifts_tagged["target_id"] = uplifts_tagged["model_id"].replace(models_dict)

    direct_targets   = [c[:-5] for c in direct_cols]    # strip "_d1nq"
    indirect_targets = [c[:-4] for c in indirect_cols]  # strip "_1nq"

    uplift_parts = []
    # Wybrane kwartaly, zapisywane NIEZALEZNIE od tego, czy ich uplift przeszedl
    # bramke placebo. W przebiegu z 2026-12-09 zadna para d1nq nie przeszla, wiec
    # w bazie zostal tylko pierscien, a zbior kwartalow do remontu — czyli
    # wlasciwy produkt tej pracy — nie zostal utrwalony nigdzie.
    selection_parts: list[dict] = []
    for res_k in scenario_results:
        direct_blocks    = gdf.loc[res_k["sel"],  "block_id"].unique().tolist()
        spillover_blocks = gdf.loc[res_k["spil"], "block_id"].unique().tolist()

        part_d1nq = uplifts_tagged[
            (uplifts_tagged["treatment"] == "d1nq") &
            (uplifts_tagged["target_id"].isin(direct_targets)) &
            (uplifts_tagged["block_id"].isin(direct_blocks))
        ]
        part_1nq = uplifts_tagged[
            (uplifts_tagged["treatment"] == "1nq") &
            (uplifts_tagged["target_id"].isin(indirect_targets)) &
            (uplifts_tagged["block_id"].isin(spillover_blocks))
        ]
        # ── Niezmienniki, sprawdzane przy KAZDYM scenariuszu ─────────────────
        #
        # Przebieg z 2026-12-09 pokazal, ze te dwie liczby moga sie rozjechac:
        # funkcja celu i maski byly spojne (obj * max|U| zgadzalo sie z suma po
        # masce), a do results.uplifts_optimization trafil inny zbior blokow —
        # dla trzech scenariuszy z 51 suma upliftow byla wyzsza, niz pozwala
        # funkcja celu. Bez kontroli w tym miejscu wyszlo to na jaw dopiero przy
        # recznym porownaniu z baza, po kilku godzinach solvera.
        #
        # Kontrola jest tania i lokalizuje blad dokladnie tam, gdzie powstaje.
        n_spil_mask = int(res_k["spil"].sum())
        n_sel_mask = int(res_k["sel"].sum())
        if len(spillover_blocks) != n_spil_mask or len(direct_blocks) != n_sel_mask:
            raise RuntimeError(
                f"{res_k['optimization_id']}: maska mowi o {n_sel_mask} blokach "
                f"bezposrednich i {n_spil_mask} w pierscieniu, a z gdf wyszlo "
                f"{len(direct_blocks)} i {len(spillover_blocks)} — zbior blokow "
                "rozjechal sie z rozwiazaniem solvera."
            )
        if len(part_1nq) != len(spillover_blocks) * max(1, len(indirect_targets)):
            raise RuntimeError(
                f"{res_k['optimization_id']}: {len(spillover_blocks)} blokow "
                f"pierscienia i {len(indirect_targets)} zmiennych daje "
                f"{len(spillover_blocks) * len(indirect_targets)} wierszy, a "
                f"zlozylo sie {len(part_1nq)} — w results.uplifts trafily "
                "zduplikowane wiersze albo dwa modele wskazuja na ta sama zmienna."
            )

        # Zgodnosc funkcji celu z rozwiazaniem calkowitym jest sprawdzana w
        # _solve_scenario, gdzie dostepny jest pelny wektor y — tutaj maska
        # pierscienia ma odjete bloki leczone, wiec przy spill_on_treated=True
        # te same liczby juz by sie nie zgadzaly. Solve niezgodny jest tam
        # odrzucany i nie dochodzi do tego miejsca.

        part = pd.concat([part_d1nq, part_1nq]).copy()
        part["optimization_id"] = res_k["optimization_id"]
        uplift_parts.append(part)
        selection_parts.extend(
            [{"optimization_id": res_k["optimization_id"], "block_id": int(b_id),
              "role": "direct"} for b_id in direct_blocks] +
            [{"optimization_id": res_k["optimization_id"], "block_id": int(b_id),
              "role": "spillover"} for b_id in spillover_blocks]
        )

    uplifts_final = (
        pd.concat(uplift_parts)
        .drop(columns=["target_id"])
        .reset_index(drop=True)
    )
    uplifts_final = uplifts_final[
        ["optimization_id", "model_id", "block_id", "treatment", "uplift"]
    ]
    log.info("uplifts_final: %d rows across %d scenarios",
             len(uplifts_final), len(scenario_results))

    # ── 10. Summary — one row per scenario, with the real objective value ────
    run_at = datetime.datetime.now(tz=datetime.timezone.utc)
    opt_summary = pd.DataFrame([
        {
            "optimization_id":          res_k["optimization_id"],
            "cost_used":                float(cost[res_k["sel"]].sum()),
            "cost_limit":               res_k["cost_limit"],
            "objective_function_value": res_k["objective"],
            "solver_status":            res_k["solver_status"],
            "solution_status":          res_k["solution_status"],
            "proximity_criterion":      config.proximity_criterion,
            "spillover_criterion":      config.spillover_criterion,
            "treatment_spillovers":     config.spill_on_treated,
            "clusters_number":          config.n_clusters,
            "time_limit":               config.time_limit,
            "run_at":                   run_at,
        }
        for res_k in scenario_results
    ])

    # ── 11. Weights, long format — one row per (optimization, model, uplift) ─
    weights_df = pd.DataFrame([
        {
            "optimization_id": res_k["optimization_id"],
            "model_id":        target_to_model[col[:-5] if col.endswith("_d1nq") else col[:-4]],
            "uplift":          col,
            "uplift_weight":   weight,
        }
        for res_k in scenario_results
        for col, weight in weights.items()
    ])
    log.info("weights_df: %d rows (%d uplift columns × %d scenarios)",
             len(weights_df), len(weights), len(scenario_results))

    # ── 12. Optimised vs random allocation of the same budget ────────────────
    totals_df = _random_benchmark(
        config, scenario_results, U_raw, direct_cols, indirect_cols,
        cost, neigh, neigh_spill, target_to_model,
    )

    selection_df = pd.DataFrame(
        selection_parts,
        columns=["optimization_id", "block_id", "role"],
    )
    log.info(
        "selection_df: %d wierszy (bezposrednie=%d, pierscien=%d)",
        len(selection_df),
        int((selection_df["role"] == "direct").sum()) if len(selection_df) else 0,
        int((selection_df["role"] == "spillover").sum()) if len(selection_df) else 0,
    )

    return OptimizationResult(
        uplifts_final=uplifts_final,
        summary=opt_summary,
        weights_df=weights_df,
        totals_df=totals_df,
        selection_df=selection_df,
    )
