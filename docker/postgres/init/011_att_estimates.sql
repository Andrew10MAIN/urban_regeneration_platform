-- =============================================================================
-- 011_att_estimates.sql
-- Average treatment effect on the treated, per model and treatment arm,
-- together with the spatial placebo that decides whether it may be used.
--
-- Files in this directory run automatically only when the PostGIS volume is
-- created from scratch. On an existing database, apply this one by hand:
--
--   docker exec -i urban_platform_db psql -U urban_user -d urban_db \
--       < docker/postgres/init/011_att_estimates.sql
--
-- Idempotent — safe to re-run.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- results.att_estimates
--
-- One row per (model_id, treatment). model_id carries both the estimator and
-- the outcome, so the same ordinal means the same study across estimators:
--   CF00000000002  — Causal Forest on the second outcome
--   DID00000000002 — difference-in-differences on that same outcome, same
--                    confounders, same pre/post periods
--
-- verdict is the gate for everything downstream. Only uplifts of a
-- (model, treatment) pair marked 'passes_placebo_test' are allowed into the
-- optimisation, so an effect that a fake treatment in the control area
-- reproduces never reaches the policy recommendation.
--
-- The confidence interval is stored as two numeric columns rather than one
-- text field: a bound you can filter and plot is worth more than a formatted
-- string, and a column named "95_ci_att" would need double quotes in every
-- single query, because an SQL identifier cannot begin with a digit.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS results.att_estimates (
    model_id                          TEXT NOT NULL
        REFERENCES results.models(model_id) ON DELETE CASCADE,
    target                            TEXT NOT NULL,
    treatment                         TEXT NOT NULL,
    att                               DOUBLE PRECISION,
    att_ci_low                        DOUBLE PRECISION,
    att_ci_high                       DOUBLE PRECISION,
    placebo_spatial_att_absmax        DOUBLE PRECISION,
    placebo_spatial_share_significant DOUBLE PRECISION,
    p_spatial                         DOUBLE PRECISION,
    verdict                           TEXT NOT NULL,
    run_at                            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (model_id, treatment),
    CONSTRAINT att_estimates_verdict_check
        CHECK (verdict IN ('passes_placebo_test', 'not_passes_placebo_test'))
);

CREATE INDEX IF NOT EXISTS idx_att_estimates_verdict
    ON results.att_estimates(verdict);
CREATE INDEX IF NOT EXISTS idx_att_estimates_target
    ON results.att_estimates(target, treatment);


-- Widok wygodny do raportowania: przedzial zlozony w jeden napis, tak jak w
-- tabeli werdyktu w notebooku. Do filtrowania i wykresow uzywaj kolumn
-- liczbowych z tabeli powyzej.
CREATE OR REPLACE VIEW results.att_estimates_report AS
SELECT
    model_id,
    target,
    treatment,
    ROUND(att::numeric, 4)                                AS att,
    '[' || ROUND(att_ci_low::numeric, 4) || ', '
        || ROUND(att_ci_high::numeric, 4) || ']'          AS "95_ci_att",
    ROUND(placebo_spatial_att_absmax::numeric, 4)         AS placebo_spatial_att_absmax,
    ROUND(placebo_spatial_share_significant::numeric, 4)  AS placebo_spatial_share_significant,
    ROUND(p_spatial::numeric, 4)                          AS p_spatial,
    verdict
FROM results.att_estimates;
