-- Data-quality exceptions by series and check, with date range and series description.
-- Source tables: dq_exceptions, series_meta (written by `python -m ccr load`).
SELECT
    e.series_id,
    COALESCE(m.description, 'curve shape flag')   AS description,
    e."check",
    e.severity,
    COUNT(*)                                       AS n_exceptions,
    MIN(e.date)::DATE                              AS first_date,
    MAX(e.date)::DATE                              AS last_date
FROM dq_exceptions AS e
LEFT JOIN series_meta AS m USING (series_id)
GROUP BY e.series_id, m.description, e."check", e.severity
ORDER BY
    CASE e.severity WHEN 'error' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END,
    e.series_id,
    e."check";
