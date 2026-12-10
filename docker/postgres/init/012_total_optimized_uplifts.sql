-- =============================================================================
-- 012_total_optimized_uplifts.sql
-- Total uplift of an optimised allocation next to the total uplift of a
-- random allocation of the same budget.
--
-- Files in this directory run automatically only when the PostGIS volume is
-- created from scratch. On an existing database, apply this one by hand:
--
--   docker exec -i urban_platform_db psql -U urban_user -d urban_db \
--       < docker/postgres/init/012_total_optimized_uplifts.sql
--
-- Idempotent — safe to re-run.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- results.total_optimized_uplifts
--
-- One row per (optimization_id, model_id, treatment), i.e. per budget
-- scenario and per uplift that passed the placebo test and therefore entered
-- the objective function.
--
--   uplift_sum_optimized — sum of the raw (unscaled, unweighted) uplifts over
--                          the blocks the ILP selected: directly treated
--                          blocks for treatment 'd1nq', the induced spillover
--                          ring for '1nq'. Same quantity as the matching rows
--                          of results.uplifts_optimization, pre-aggregated.
--
--   uplift_sum_random    — the counterfactual: the mean of that same sum over
--                          n_random_draws random allocations of the identical
--                          budget. Each draw grows a contiguous cluster
--                          breadth-first from a random seed block and keeps
--                          adding randomly chosen neighbours until no further
--                          block fits the budget, then induces its spillover
--                          ring exactly as the ILP does.
--
-- The point of storing both is that the draws honour every constraint the ILP
-- honours — same budget, same contiguity criterion, same cluster count, same
-- spillover reach — and differ only in how the blocks were chosen. The gap
-- between the two columns is therefore attributable to selecting on predicted
-- uplift, and not to the geometry or the size of the programme.
--
-- Both columns are in the natural units of the outcome variable, so they are
-- comparable across scenarios but not across models.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS results.total_optimized_uplifts (
    optimization_id       TEXT NOT NULL
        REFERENCES results.optimization_summary(optimization_id) ON DELETE CASCADE,
    model_id              TEXT NOT NULL
        REFERENCES results.models(model_id) ON DELETE CASCADE,
    treatment             TEXT NOT NULL,
    uplift_sum_optimized  DOUBLE PRECISION,
    uplift_sum_random     DOUBLE PRECISION,
    PRIMARY KEY (optimization_id, model_id, treatment)
);

CREATE INDEX IF NOT EXISTS idx_total_optimized_uplifts_model
    ON results.total_optimized_uplifts(model_id, treatment);


-- Widok raportowy: oba warianty obok siebie plus przewaga optymalizacji nad
-- losowym doborem, wyrazona i w jednostkach zmiennej wynikowej, i w procentach.
-- Procent liczony tylko tam, gdzie losowa suma jest niezerowa.
CREATE OR REPLACE VIEW results.total_optimized_uplifts_report AS
SELECT
    t.optimization_id,
    s.cost_limit,
    s.cost_used,
    t.model_id,
    m.target_id,
    t.treatment,
    ROUND(t.uplift_sum_optimized::numeric, 4) AS uplift_sum_optimized,
    ROUND(t.uplift_sum_random::numeric, 4)    AS uplift_sum_random,
    ROUND((t.uplift_sum_optimized - t.uplift_sum_random)::numeric, 4) AS uplift_gain,
    CASE
        WHEN t.uplift_sum_random IS NULL OR t.uplift_sum_random = 0 THEN NULL
        ELSE ROUND(
            (100.0 * (t.uplift_sum_optimized - t.uplift_sum_random)
                   / ABS(t.uplift_sum_random))::numeric, 2)
    END AS uplift_gain_pct
FROM results.total_optimized_uplifts t
JOIN results.optimization_summary s USING (optimization_id)
JOIN results.models m             ON m.model_id = t.model_id;
