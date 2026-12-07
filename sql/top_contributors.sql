-- Trades ranked by standalone EPE within each netting set (uncollateralized).
-- Standalone EPE ignores netting, so the shares are not additive contributions to the
-- netted EPE; Euler attribution (Phase 2) gives those.
SELECT
    netting_set,
    trade_id,
    type,
    standalone_epe,
    standalone_epe / SUM(standalone_epe) OVER (PARTITION BY netting_set) AS share_of_standalone,
    RANK() OVER (PARTITION BY netting_set ORDER BY standalone_epe DESC) AS rank
FROM trade_exposure
ORDER BY netting_set, rank;
