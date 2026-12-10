-- =============================================================================
-- 013_placebo_draws.sql
-- Pojedyncze losowania placebo — rozklad, na podstawie ktorego powstaje
-- werdykt w results.att_estimates.
--
-- Files in this directory run automatically only when the PostGIS volume is
-- created from scratch. On an existing database, apply this one by hand:
--
--   docker exec -i urban_platform_db psql -U urban_user -d urban_db \
--       < docker/postgres/init/013_placebo_draws.sql
--
-- Idempotent — safe to re-run.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- results.placebo_draws
--
-- Jeden wiersz na (model_id, placebo_type, draw, treatment): efekt, jaki dany
-- estymator zwrocil na jednym losowaniu sztucznego leczenia.
--
-- Bez tej tabeli baza trzymala wylacznie agregaty rozkladu placebo — maksimum
-- modulu i p-wartosc — a to za malo, zeby odtworzyc rysunek wrazliwosci.
-- Histogram efektow placebo z pionowa linia efektu rzeczywistego, caterpillar
-- przedzialow z poszczegolnych losowan i porownanie estymatorow wymagaja
-- wszystkich losowan, nie ich podsumowania. Dotychczas istnialy one tylko w
-- experiments/spatial_models/results/placebo_spatial.csv, czyli w pliku
-- nadpisywanym przy kazdym uruchomieniu i bez identyfikatora przebiegu.
--
-- model_id jest tym samym kluczem co w results.att_estimates, wiec niesie i
-- estymator, i outcome: CF00000000002 oraz DID00000000002 to ten sam study
-- policzony dwiema metodami. Dzieki temu zlaczenie losowan z efektem
-- rzeczywistym idzie wprost po (model_id, treatment).
--
-- placebo_type rozdziela trzy rodzaje analizy wrazliwosci:
--   'spatial'     — sztuczne dwuramienne leczenie w obszarze kontrolnym
--   'permutation' — losowa permutacja przypisania do leczenia
--   'time'        — okno pre/post przesuniete przed start programu
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS results.placebo_draws (
    model_id     TEXT NOT NULL
        REFERENCES results.models(model_id) ON DELETE CASCADE,
    placebo_type TEXT NOT NULL,
    draw         INTEGER NOT NULL,
    treatment    TEXT NOT NULL,
    att          DOUBLE PRECISION,
    att_ci_low   DOUBLE PRECISION,
    att_ci_high  DOUBLE PRECISION,
    n_blocks     INTEGER,
    significant  BOOLEAN,
    run_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (model_id, placebo_type, draw, treatment),
    CONSTRAINT placebo_draws_type_check
        CHECK (placebo_type IN ('spatial', 'permutation', 'time'))
);

CREATE INDEX IF NOT EXISTS idx_placebo_draws_lookup
    ON results.placebo_draws(model_id, treatment, placebo_type);


-- Widok pod rysunek wrazliwosci: kazde losowanie placebo z doklejonym efektem
-- rzeczywistym, progiem werdyktu i samym werdyktem. Jedno zapytanie na jeden
-- panel wykresu — histogram att_placebo, linia pionowa na att_real, pasmo na
-- placebo_absmax.
CREATE OR REPLACE VIEW results.placebo_draws_report AS
SELECT
    d.model_id,
    CASE WHEN d.model_id LIKE 'DID%' THEN 'did' ELSE 'causal_forest' END
                                              AS estimator,
    m.target_id,
    d.treatment,
    d.placebo_type,
    d.draw,
    d.att                                     AS att_placebo,
    d.att_ci_low                              AS att_placebo_ci_low,
    d.att_ci_high                             AS att_placebo_ci_high,
    d.significant                             AS placebo_significant,
    a.att                                     AS att_real,
    a.att_ci_low                              AS att_real_ci_low,
    a.att_ci_high                             AS att_real_ci_high,
    a.placebo_spatial_att_absmax              AS placebo_absmax,
    a.p_spatial,
    a.verdict
FROM results.placebo_draws d
JOIN results.models m        ON m.model_id = d.model_id
LEFT JOIN results.att_estimates a
       ON a.model_id = d.model_id AND a.treatment = d.treatment;
