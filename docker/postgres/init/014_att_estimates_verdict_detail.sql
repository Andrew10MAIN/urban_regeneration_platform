-- =============================================================================
-- 014_att_estimates_verdict_detail.sql
-- Powod werdyktu, nie tylko sam werdykt.
--
-- Files in this directory run automatically only when the PostGIS volume is
-- created from scratch. On an existing database, apply this one by hand:
--
--   docker exec -i urban_platform_db psql -U urban_user -d urban_db \
--       -f /docker-entrypoint-initdb.d/014_att_estimates_verdict_detail.sql
--
-- Idempotent — safe to re-run.
-- =============================================================================

-- ---------------------------------------------------------------------------
-- verdict ma tylko dwie dopuszczalne wartosci, bo steruje tym, co wejdzie do
-- optymalizacji. Do opisu wyniku to za malo: odrzucenie moze miec dwa zupelnie
-- rozne powody i czytelnik musi je rozroznic.
--
--   'not significant' — przedzial samego estymatora obejmuje zero. Tak odpada
--     DiD, ktory przy 18 jednostkach leczonych uczciwie przyznaje sie do
--     szerokiego przedzialu.
--   'significant but does not exceed placebo — rejected' — przedzial mowi, ze
--     efekt jest istotny, a rozklad placebo pokazuje efekty tej samej
--     wielkosci tam, gdzie zadnego programu nie bylo. Tak odpada Causal
--     Forest, ktorego przedzial uznaje sztuczne leczenie za istotne w
--     wiekszosci losowan.
--
-- Opisy sa po angielsku, bo wedruja wprost do tabel w rozprawie. Decyzja
-- przejscia nie jest z nich odczytywana — run_studies.py zwraca ja osobno —
-- wiec przeredagowanie opisu nie przestawi bramki do optymalizacji.
--
-- caveat zostaje osobno, bo dotyczy takze par, ktore przeszly: mowi o
-- zastrzezeniach do interpretacji, a nie o decyzji. Puste zastrzezenie jest
-- zapisywane jako NULL, nie jako pusty napis, zeby "brak uwag" dalo sie
-- filtrowac przez IS NULL.
-- ---------------------------------------------------------------------------
ALTER TABLE results.att_estimates
    ADD COLUMN IF NOT EXISTS verdict_detail TEXT;
ALTER TABLE results.att_estimates
    ADD COLUMN IF NOT EXISTS caveat         TEXT;


-- Widok raportowy przebudowany, zeby powod decyzji byl widoczny obok werdyktu.
DROP VIEW IF EXISTS results.att_estimates_report;
CREATE VIEW results.att_estimates_report AS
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
    verdict,
    verdict_detail,
    caveat
FROM results.att_estimates;
