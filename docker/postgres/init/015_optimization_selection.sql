-- =============================================================================
-- 015_optimization_selection.sql
-- Ktore kwartaly wybrala optymalizacja — niezaleznie od bramki placebo.
--
-- Files in this directory run automatically only when the PostGIS volume is
-- created from scratch. On an existing database, apply this one by hand:
--
--   docker exec -i urban_platform_db psql -U urban_user -d urban_db \
--       -f /docker-entrypoint-initdb.d/015_optimization_selection.sql
--
-- Idempotent — safe to re-run.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- results.optimization_selection
--
-- Dotychczas rozwiazanie ILP bylo utrwalane tylko poprzez
-- results.uplifts_optimization, a tam trafiaja wiersze wylacznie dla par
-- (model, ramie), ktore przeszly test placebo. W przebiegu z 2026-12-09 zadna
-- para d1nq nie przeszla, wiec zapisal sie sam pierscien, a zbior kwartalow do
-- remontu — czyli wlasciwa rekomendacja tej pracy — nie zostal nigdzie
-- zachowany. Nie dalo sie ani narysowac mapy "co remontowac", ani sprawdzic, czy
-- zapisane rozwiazanie jest w ogole dopuszczalne.
--
-- Ta tabela jest wiec zapisem samej DECYZJI, oddzielonym od tego, jakie efekty
-- wolno bylo tej decyzji przypisac. To dwie rozne rzeczy i nie powinny dzielic
-- jednej tabeli.
--
--   role = 'direct'    — kwartal wybrany do remontu, obciazajacy budzet;
--                        te kwartaly tworza jeden spojny obszar (rook)
--   role = 'spillover' — kwartal nieleczony, ktoremu funkcja celu przypisala
--                        efekt posredni od leczonego sasiada (queen)
--
-- Uwaga interpretacyjna: pierscien to NIE jest pelne otoczenie geometryczne
-- wybranego obszaru. Zmienna y w modelu jest ograniczona z gory przez obecnosc
-- leczonego sasiada, wiec kwartal o ujemnym uplifcie solver zostawia z y = 0,
-- mimo ze fizycznie z leczonym sasiaduje. Tu zapisane jest to, co weszlo do
-- funkcji celu.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS results.optimization_selection (
    optimization_id TEXT NOT NULL
        REFERENCES results.optimization_summary(optimization_id) ON DELETE CASCADE,
    block_id        INTEGER NOT NULL,
    role            TEXT NOT NULL,
    PRIMARY KEY (optimization_id, block_id, role),
    CONSTRAINT optimization_selection_role_check
        CHECK (role IN ('direct', 'spillover'))
);

CREATE INDEX IF NOT EXISTS idx_optimization_selection_block
    ON results.optimization_selection(block_id, role);
CREATE INDEX IF NOT EXISTS idx_optimization_selection_role
    ON results.optimization_selection(optimization_id, role);


-- Widok pod mape: wybor z geometria i kosztem, gotowy do wczytania przez
-- geopandas jednym zapytaniem.
CREATE OR REPLACE VIEW results.optimization_selection_geom AS
SELECT
    s.optimization_id,
    s.block_id,
    s.role,
    p.costs,
    g.geometry
FROM results.optimization_selection s
JOIN core.urban_blocks_geom g USING (block_id)
LEFT JOIN results.predicted_reg_prices p
       ON p.block_id = s.block_id AND s.role = 'direct';
