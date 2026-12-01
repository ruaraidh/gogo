"""gogo as a DBE-P consumer (design/dbep-migration.md, step G1): the chain takes its arcs from DBE-P back-ends.

* the chain asks the registered back-ends for every arc, at TDB seconds past J2000 (the scenario epoch plus the chain's time);
* every back-end is checked with `dbep.check` against what the chain needs, and one that does not fit (an impulse in RTN) is refused;
* the observation Jacobians that the information matrix is built from agree with finite differences of the whole pipeline (the state composed
  by the reference `Trajectory.state`, then the observable), on a Kepler case, a case with impulses and the patched flyby.
The golden tests (`test_golden.py`) hold the numbers: the maths is unchanged, so they pass at their existing tolerances."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dbep
from golden import cases
from gogo.backends import SegmentBackend
from gogo.core import backend, information as I, observables as O
from gogo.core.compile import compile_model
from gogo.core.trajectory import Kepler
from gogo.epoch import seconds_past_j2000


@pytest.fixture
def recording_factory():
    """Register a factory that records every step the chain asks for; restore gogo's own afterwards."""
    calls = []

    class Recording:
        def __init__(self, segment):
            self._b = SegmentBackend(segment, "NATIVE")

        def describe(self):
            return self._b.describe()

        def step(self, z, u, t, dt, p):
            jax.debug.callback(lambda v: calls.append(float(v)), t)          # the epoch the chain asks for (traced inside its scan)
            return self._b.step(z, u, t, dt, p)

    original = backend._factory
    backend.register(Recording)
    yield calls
    backend.register(original)


def test_the_chain_steps_through_the_registered_back_ends(recording_factory):
    scn = cases.CASES["kepler_manoeuvre"]()
    model, src = compile_model(scn)
    traj = model.trajectory
    assert traj.t_epoch == pytest.approx(seconds_past_j2000(scn.start_epoch))
    arcs = traj.arcs()
    traj.at(arcs, 0.5 * scn.t_end)
    assert recording_factory, "the chain did not ask the back-end for any arc"
    t = np.array([float(x) for x in recording_factory])
    assert np.all(t >= traj.t_epoch - 1e-6) and np.all(t <= traj.t_epoch + scn.t_end + 1e-6)     # TDB s past J2000, inside the scenario


def test_a_back_end_that_does_not_fit_the_chain_is_refused():
    """The chain applies impulses in ICRF; a back-end whose impulse is declared in RTN is refused by dbep.check when it is first asked for."""
    class Rtn(SegmentBackend):
        def describe(self):
            d = super().describe()
            return dataclasses.replace(d, controls=(dbep.Control("dv", (3,), "delta_v", "km/s", "RTN:EARTH"),))

    original = backend._factory
    try:
        backend.register(lambda segment: Rtn(segment, "NATIVE"))
        with pytest.raises(dbep.DBEPMismatch, match="frame is 'RTN:EARTH', required 'ICRF'"):
            backend.for_segment(Kepler(398600.4418, 20))
    finally:
        backend.register(original)


def _first_pass(src):
    p = src.passes
    k = 0
    return dict(t=0.5 * float(p.a[k] + p.b[k]), station=int(p.station[k]), station2=int(p.station2[k]), obs=int(p.obs[k]),
                body=int(p.body[k]), body2=int(p.body2[k]))


@pytest.mark.parametrize("name", ["kepler", "kepler_manoeuvre", "flyby"])
def test_observation_jacobians_equal_finite_differences_of_the_pipeline(name):
    """G = dh/dq from the chain (back-end steps, transition matrices) against central differences of h(state(t, p_nom + S q)), the state
    composed by `Trajectory.state` (the segments' `propagate`, no matrices). Columns of shared biases are left out (they do not go through
    the dynamics)."""
    model, src = compile_model(cases.CASES[name]())
    traj, geom = model.trajectory, model.geometry
    lk = _first_pass(src)
    G = np.asarray(I.sensitivity(model, traj.arcs(), lk["t"], lk["station"], lk["station2"], lk["obs"], lk["body"], lk["body2"]))
    o = O.observables()[lk["obs"]]
    ctx = geom.link_context(lk["t"], lk["station"], lk["station2"])
    S = np.asarray(traj.scale)
    S = np.diag(S) if S.ndim == 1 else S

    def h(q):
        x = traj.state(lk["t"], traj.p_nom + jnp.asarray(S) @ q)
        xa, xb = x[6 * lk["body"]:6 * lk["body"] + 6], x[6 * lk["body2"]:6 * lk["body2"] + 6]
        return jnp.atleast_1d(o.h(ctx, xa, xb) if o.pair else o.h(ctx, xa))

    n_dyn = traj.n if model.bias_base < 0 else model.bias_base
    # q is prior-normalised: a step of 0.01 sigma. Measured error (Kepler Doppler, against step): 3e-5 / 2e-7 / 3e-9 for 1e-6 / 1e-4 / 1e-2 sigma:
    # rounding of a 1e8 km geometry dominates small steps, and the observables are linear over a fraction of the prior. A 0.1 % error in
    # the transition matrices gives 1e-3 here.
    eps = 1e-2
    fd = np.stack([(np.asarray(h(jnp.zeros(traj.n).at[j].set(eps))) - np.asarray(h(jnp.zeros(traj.n).at[j].set(-eps)))) / (2 * eps)
                   for j in range(n_dyn)], axis=-1)
    got = G[:o.dim, :n_dyn]
    err = float(np.max(np.abs(got - fd))) / float(np.max(np.abs(got)))       # relative to the largest entry (no floor of 1: G can be small)
    assert err < 1e-6, f"{name}: {err:.2e}"


def test_a_flyby_arc_reaches_the_chain_heliocentric_through_dbep_converted():
    """Step G1b: the planetocentric arc of a flyby is requested relative to the Sun (dbep.Converted with the scenario environment, DE440), so every arc of the
    chain shares one heliocentric ICRF state and the chain does no frame arithmetic at the patches."""
    model, _ = compile_model(cases.CASES["flyby"]())
    segs = [sg for ch in model.trajectory.chains for sg in ch.arc_segments()]
    plan = [sg for sg in segs if type(sg).__name__ == "Planetocentric"]
    assert plan, "the flyby has no planetocentric arc"
    b = backend.for_segment(plan[0])
    assert isinstance(b, dbep.Converted)
    assert [s.centre for s in b.describe().state] == ["SUN", "SUN"] and "de440" in b.describe().ephemeris
    assert not hasattr(model.geometry, "axes")                                        # one set of axes in the core: ICRF
