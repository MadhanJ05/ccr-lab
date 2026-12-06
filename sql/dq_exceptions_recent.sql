-- Every error and warning in the window before the valuation date.
-- Parameters: $start_date, $end_date (DATE).
SELECT
    series_id,
    date::DATE AS date,
    "check",
    severity,
    value,
    detail
FROM dq_exceptions
WHERE severity IN ('error', 'warning')
  AND date BETWEEN $start_date AND $end_date
ORDER BY date DESC, series_id, "check";
