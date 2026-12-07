-- Exposure profile by netting set and collateral basis, summarized by year of life.
-- Reads exposure_profile (one row per netting set, basis and exposure date).
SELECT
    netting_set,
    basis,
    CAST(CEIL(t) AS INTEGER) AS year,
    AVG(ee) AS avg_ee,
    MAX(ee) AS max_ee,
    MAX(pfe_97_5) AS max_pfe_97_5
FROM exposure_profile
WHERE t > 0
GROUP BY netting_set, basis, CAST(CEIL(t) AS INTEGER)
ORDER BY netting_set, basis, year;
