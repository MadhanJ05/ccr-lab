"""SA-CCR EAD for the portfolio's netting sets, compared with an internal-model-style EAD.

For each netting set and collateral basis: SA-CCR EAD with its components, and
1.4 x EEPE from the simulation (the IMM EAD form, CRE53, with alpha 1.4). Netting set A
under its CSA is margined: C is the variation margin held today, the classical model's
c(V(0)) with the H + MTA band, and NICA is 0 (no initial margin). The uncollateralized
basis of A is the same trades as if there were no CSA (C = 0).

Variants show what moves the number: the no-offset IR formula, a swap moved across the
5-year bucket edge, the US commercial end-user alpha of 1 and a 20-day MPoR. The class
table compares how each approach nets: within an asset class, and across classes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ccr.collateral.csa import CSA
from ccr.products.base import Market
from ccr.products.portfolio import Portfolio
from ccr.saccr import saccr as S
from ccr.saccr.mapping import to_saccr

IMM_ALPHA = 1.4  # CRE53: EAD = alpha x Effective EPE


@dataclass
class SACCRRun:
    summary: pd.DataFrame
    trades: pd.DataFrame
    variants: pd.DataFrame
    classes: pd.DataFrame


def margin_terms(csa: CSA, mpor_business_days: float | None = None) -> S.MarginTerms:
    """SA-CCR margin inputs from the CSA. The MPoR is at least the CRE52.50 floor for
    daily margining; NICA is 0 (no independent amount or initial margin)."""
    mpor = mpor_business_days if mpor_business_days is not None else csa.mpor_business_days
    return S.MarginTerms(
        threshold=csa.threshold,
        mta=csa.mta,
        nica=0.0,
        mpor_business_days=max(mpor, S.mpor_floor_business_days(1.0)),
    )


def result_row(name: str, basis: str, res: S.SACCRResult, eepe: float) -> dict[str, Any]:
    imm = IMM_ALPHA * eepe
    return {
        "netting_set": name,
        "basis": basis,
        "v": res.v,
        "c": res.c,
        "rc": res.rc,
        "addon_ir": res.addon_ir,
        "addon_fx": res.addon_fx,
        "addon_eq": res.addon_eq,
        "addon": res.addon,
        "multiplier": res.multiplier,
        "pfe": res.pfe,
        "alpha": res.alpha,
        "ead_uncapped": res.ead_uncapped,
        "ead": res.ead,
        "eepe": eepe,
        "ead_imm": imm,
        "ratio": res.ead / imm if imm > 0 else float("nan"),
    }


def quadrature_row(name: str, basis: str, res: S.SACCRResult, eepe: float) -> dict[str, Any]:
    """Illustration, not part of CRE52: asset class add-ons combined as if independent,
    sqrt(IR^2 + FX^2 + EQ^2), in place of the sum CRE52.25 requires. Uncapped."""
    agg = float(np.sqrt(res.addon_ir**2 + res.addon_fx**2 + res.addon_eq**2))
    m = S.multiplier(res.v, res.c, agg)
    ead = res.alpha * (res.rc + m * agg)
    row = result_row(name, basis, res, eepe)
    row.update(addon=agg, multiplier=m, pfe=m * agg, ead_uncapped=ead, ead=ead)
    row["ratio"] = ead / row["ead_imm"] if row["ead_imm"] > 0 else float("nan")
    return {"variant": "asset classes in quadrature (illustration, not CRE52)", **row}


def run_saccr(
    scfg: dict[str, Any],
    pf: Portfolio,
    market: Market,
    pv_t0: dict[str, float],
    csas: dict[str, CSA | None],
    eepe: dict[tuple[str, str], float],
    eepe_of: Callable[[Sequence[str]], float],
) -> SACCRRun:
    """``csas`` maps netting set to its CSA (None if unmargined); ``eepe`` is keyed by
    (netting set, basis); ``eepe_of`` gives the uncollateralized EEPE of any set of trades
    netted together (one trade alone, or one asset class)."""
    summary, trade_rows, variants, classes = [], [], [], []
    for name, ns in pf.netting_sets.items():
        trades = [to_saccr(p, market) for p in ns.trades]
        v = float(sum(pv_t0[p.trade_id] for p in ns.trades))
        csa = csas.get(name)
        bases: list[tuple[str, float, S.MarginTerms | None, CSA | None]] = [
            ("uncollateralized", 0.0, None, None)
        ]
        if csa is not None:
            bases.append(("collateralized", float(csa.collateral(v)), margin_terms(csa), csa))
        for basis, c, margin, csa_b in bases:
            ee = eepe[name, basis]
            res = S.ead(trades, v, c, margin)
            summary.append(result_row(name, basis, res, ee))
            cases = [
                ("base", res),
                ("IR no-offset formula", S.ead(trades, v, c, margin, ir_offset=False)),
            ]
            mv = scfg.get("bucket_variant")
            if mv and any(t.trade_id == mv["trade"] for t in trades):
                moved = S.with_bucket(trades, mv["trade"], int(mv["bucket"]))
                cases.append(
                    (f"{mv['trade']} in IR bucket {mv['bucket']}", S.ead(moved, v, c, margin))
                )
            if name in scfg.get("commercial_end_user_variant", []):
                cases.append(
                    ("alpha 1 (US commercial end-user)", S.ead(trades, v, c, margin, alpha=1.0))
                )
            if csa_b is not None and scfg.get("mpor_variant_business_days"):
                d = float(scfg["mpor_variant_business_days"])
                cases.append(
                    (f"MPoR {d:g} business days", S.ead(trades, v, c, margin_terms(csa_b, d)))
                )
            variants += [{"variant": lab, **result_row(name, basis, r, ee)} for lab, r in cases]
            variants.append(quadrature_row(name, basis, res, ee))
        # trade level: inputs on the unmargined basis, plus each trade as its own netting set
        tt = S.trade_table(trades, None)
        tt.insert(0, "netting_set", name)
        alone = [S.ead([t], pv_t0[t.trade_id], 0.0, None) for t in trades]
        tt["standalone_rc"] = [r.rc for r in alone]
        tt["standalone_addon"] = [r.addon for r in alone]
        tt["standalone_ead"] = [r.ead for r in alone]
        tt["standalone_ead_imm"] = [IMM_ALPHA * eepe_of([t.trade_id]) for t in trades]
        tt["standalone_ratio"] = tt["standalone_ead"] / tt["standalone_ead_imm"]
        trade_rows.append(tt)
        classes += class_rows(name, trades, tt, S.ead(trades, v, 0.0, None), eepe_of)
    return SACCRRun(
        pd.DataFrame(summary),
        pd.concat(trade_rows, ignore_index=True),
        pd.DataFrame(variants),
        pd.DataFrame(classes),
    )


def class_rows(
    name: str,
    trades: list[S.SACCRTrade],
    tt: pd.DataFrame,
    res: S.SACCRResult,
    eepe_of: Callable[[Sequence[str]], float],
) -> list[dict[str, Any]]:
    """Netting within each asset class and across the netting set, unmargined.

    SA-CCR side: the class add-on against the sum of the trades' standalone add-ons (the
    "all" row uses EAD). Model side: 1.4 x EEPE of the class's trades netted against the sum
    of the trades alone.
    """
    addon = {"IR": res.addon_ir, "FX": res.addon_fx, "EQ": res.addon_eq}
    rows = []
    for cls in ["IR", "FX", "EQ", "all"]:
        sel = tt if cls == "all" else tt[tt["asset_class"] == cls]
        if sel.empty:
            continue
        ids = list(sel["trade_id"])
        sa_alone = float(sel["standalone_ead" if cls == "all" else "standalone_addon"].sum())
        sa_net = res.ead if cls == "all" else addon[cls]
        imm_alone = float(sel["standalone_ead_imm"].sum())
        imm_net = IMM_ALPHA * eepe_of(ids)
        rows.append(
            {
                "netting_set": name,
                "asset_class": cls,
                "trades": " ".join(ids),
                "saccr_measure": "EAD" if cls == "all" else "add-on",
                "saccr_alone": sa_alone,
                "saccr_netted": sa_net,
                "saccr_reduction": 1 - sa_net / sa_alone if sa_alone > 0 else 0.0,
                "imm_alone": imm_alone,
                "imm_netted": imm_net,
                "imm_reduction": 1 - imm_net / imm_alone if imm_alone > 0 else 0.0,
            }
        )
    return rows
