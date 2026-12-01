"""Random accelerations without a large slowdown: the chain is one `lax.scan` over its boundaries (the compiled program does not grow with the
number of impulses), and the evolution is one pass forward in time that folds every pass and event into a running square-root information
factor once (`information._evolution_forward`, above `STACK_MAX_N` parameters), instead of stacking every completed pass at every sample
(`_evolution_stacked`, kept for small problems, where it is faster).

Independent checks: the evolution equals the knowledge computed at each time on its own (`state_covariance`, which stacks the rows of every
pass that has arrived, through `available_end`), with streaming and batch latency, events, random accelerations and manoeuvres, at sample
times that fall exactly on the arrival of a pass and just before it; the arrival rule `complete_time` agrees with `available_end`; the size
of the compiled chain does not grow with the number of noise intervals."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gogo import AccelNoise, Latency, Trajectory
from gogo.core import information as I
from gogo.core.compile import compile_model
from gogo.core.sources import available_end, complete_time, max_concurrent
from gogo.units import days, hours
from golden import cases

DAY = 86400.0


def _noisy(scn, interval_h=24.0):
    tr = {k: Trajectory(*t.elements, prior=t.prior, noise=(AccelNoise(sigma_kms2=1e-11, interval=hours(interval_h)),))
          for k, t in scn.trajectories.items()}
    return replace(scn, trajectories=tr)


def _late(scn):
    """The first pass source streams its data 3 h late, the other passes arrive in batches 5 h after each pass, events 2 h late."""
    from gogo import Pass
    out, first = [], True
    for s in scn.sources:
        if isinstance(s, Pass):
            out.append(replace(s, latency=Latency(hours(3), "streaming") if first else Latency(hours(5), "batch")))
            first = False
        else:
            out.append(replace(s, latency=Latency(hours(2), "streaming")))
    return replace(scn, sources=tuple(out))


@pytest.mark.parametrize("name", ["cruise_events", "kepler_manoeuvre", "flyby"])
def test_the_evolution_is_the_knowledge_at_each_time(name):
    scn = _late(_noisy(cases.INTERFACE[name]()))
    m, src = compile_model(scn.lowered())
    p = src.passes
    done = np.sort(np.asarray(complete_time(p)))
    t_end = scn.lowered().t_end
    inside = done[(done > 0) & (done < t_end)]
    # the arrival of passes exactly, a moment before, inside passes, and a plain grid
    t = np.unique(np.concatenate([inside[:6], inside[:6] - 1.0, 0.5 * (np.asarray(p.a) + np.asarray(p.b))[:6], np.linspace(0, t_end, 9)]))
    t = jnp.asarray(t[(t >= 0) & (t <= t_end)])
    ref = np.asarray(jax.lax.map(lambda tt: I.state_covariance(m, src, tt), t))
    scale = np.sqrt(np.einsum("tii->ti", ref))
    active = max_concurrent(p)
    for path in (I._evolution_stacked, I._evolution_forward):                             # both evaluations, whatever STACK_MAX_N picks
        got = np.asarray(jax.jit(lambda mm, s, tt: path(mm, s, tt, I.NQ, active))(m, src, t))
        err = np.abs(got - ref) / (scale[:, :, None] * scale[:, None, :])                 # relative to the sigmas
        assert m.n > 6 + 3 * 3 and err.max() < 1e-7, (path.__name__, m.n, err.max())


def test_complete_time_is_the_rule_of_available_end():
    scn = _late(cases.INTERFACE["cruise_events"]())
    _, src = compile_model(scn.lowered())
    p = src.passes
    c = complete_time(p)
    for dt in (-1.0, 0.0, 1.0):
        assert np.array_equal(np.asarray(available_end(p, c + dt) >= p.b), np.full(c.shape, dt >= 0.0))


def test_the_compiled_chain_does_not_grow_with_the_number_of_noise_intervals():
    def size(interval_h):
        m, _ = compile_model(_noisy(cases.INTERFACE["kepler"](), interval_h).lowered())
        return len(jax.make_jaxpr(lambda mm: mm.trajectory.arcs())(m).jaxpr.eqns), len(m.trajectory.t_imp)

    (few, k_few), (many, k_many) = size(96.0), size(6.0)
    assert k_many > 10 * k_few and many == few
