-- Trades ranked by their Euler contribution to CVA, within each netting set and collateral
-- basis. Contributions add up to the netting set's CVA, so the shares sum to 1. A negative
-- share means the trade lowers the netting set's CVA. Standalone CVA (the trade on its own,
-- same CSA) is shown for contrast: it ignores netting, so it does not add up.
SELECT
    netting_set,
    basis,
    trade_id,
    type,
    cva_contribution,
    cva_share,
    epe_share,
    standalone_cva,
    RANK() OVER (PARTITION BY netting_set, basis ORDER BY cva_contribution DESC) AS rank
FROM trade_attribution
ORDER BY netting_set, basis DESC, rank;
