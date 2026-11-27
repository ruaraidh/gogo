"""What is recorded for a golden case and the engines that produce it.

An *engine* turns a scenario into plain arrays. The core engine (`gogo/core`) is the only one. The numbers in `data/` were recorded from the
previous engine (`gogo.fast`, removed in phase 8) and are the frozen reference the core is held to.

Only quantities that do not depend on the parameter layout are recorded: the state covariance, the line-of-sight, sky-plane and RTN
sigmas, and the analyses built on them. The layout of the parameter vector is allowed to change in the core.
"""
from __future__ import annotations

import numpy as np

from gogo import analysis as an, flyby as F, scenario as sc

GRID_HOURS = 12.0
SCALES = (0.5, 1.0, 2.0)


class CoreEngine:
    """The redesigned engine, `gogo/core`. A family it does not compile yet raises NotImplementedError (the parity test skips it); every
    phase of the redesign removes skips."""
    name = "core"

    def evolution(self, scn):
        e = sc.evolution(scn, grid_hours=GRID_HOURS, covariance=True)
        return {"t": e.t, "sigma_los": e.sigma_los, "sigma_sky": e.sigma_sky, "sigma_rtn": e.sigma_rtn, "P": e.P, "x_nom": e.x_nom}

    def dropout(self, scn):
        s = an.dropout_study(scn, p_available=None, mc_n=0)
        return {"baseline": s.baseline, "single": s.single, "marginal": s.marginal, "rank_order": s.ranking["order"].astype(float),
                "rank_cost": s.ranking["cost"], "greedy_order": s.greedy["order"].astype(float), "greedy_metric": s.greedy["metric"]}

    def noise_scaling(self, scn):
        metric, exponent = an.noise_scaling(scn, SCALES)
        return {"metric": np.asarray(metric), "exponent": np.asarray(exponent)}

    def bplane(self, scn):
        from gogo.core import bplane as B
        b = B.bplane_knowledge(scn)
        return {"nominal": b.nominal, "cov": b.cov, "S": b.S, "T": b.T, "R": b.R}


ENGINES = {"core": CoreEngine}
ANALYSES = ("evolution", "dropout", "noise_scaling", "bplane")


def record(engine, scn, analyses):
    """Flat dict {'evolution.P': array, ...} of the requested analyses of one scenario."""
    out = {}
    for a in ("evolution",) + tuple(analyses):
        for k, v in getattr(engine, a)(scn).items():
            out[f"{a}.{k}"] = np.asarray(v, float)
    return out
