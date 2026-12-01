"""The trajectory as a chain of segments joined by boundary rules.

A body's trajectory is an ordered list of arcs. Inside an arc the motion is a *segment* (cruise, Kepler, Kepler with secular J2; later
the hyperbola of a flyby). A body can also be a cached arc relative to another body (proximity operations), alone or handed over
from a plain chain at an arrival epoch. Between two arcs a *boundary rule* maps the end state
of one to the start state of the next: here an *impulse* (a velocity change that is itself a parameter); later a *patch* (change of
central body at a fixed epoch) and a frame change.

Every segment answers one question: from the state `x` at its start, what is the state after `dt`, and how does it depend on `x`
(the matrix Phi = dx(dt)/dx)? The sensitivity of the state at any time to ALL parameters, Psi = dx(t)/dp, is then built by one generic
rule, the chain rule written as matrix products:

    Psi_next_arc_start = Phi_segment(x_start, dt) @ Psi_arc_start  (+ unit columns of the impulse parameters)

so segments of different kinds, impulses and (later) patches compose without special cases. The values are computed once for the start
of every arc (`arcs`, the stored table) and every query at a time t then only propagates from the start of its own arc (`at`).

Times are seconds from the scenario epoch. The parameter vector is the layout of the `Registry` that built the trajectory: the epoch
state of every body (6 values, body after body), then the impulses, in that registry's order.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import tree_util

from . import arc_cache, backend
from .dynamics import kepler_j2_propagate, kepler_propagate


# ------------------------------------------------------------------------------------------------------------------------ segments
@dataclass(frozen=True)
class Cruise:
    """Constant velocity."""

    def propagate(self, x, dt):
        return jnp.concatenate([x[:3] + dt * x[3:], x[3:]])


@dataclass(frozen=True)
class Kepler:
    """Two-body motion about a centre of gravitational parameter `mu` [km^3/s^2] (universal variables, `n_iter` fixed Newton iterations)."""
    mu: float
    n_iter: int

    def propagate(self, x, dt):
        r, v = kepler_propagate(x[:3], x[3:], dt, self.mu, self.n_iter)
        return jnp.concatenate([r, v])


@dataclass(frozen=True)
class KeplerJ2:
    """Two-body motion with the first-order secular J2 of the central body (pole along z)."""
    mu: float
    n_iter: int
    j2: float
    req: float

    def propagate(self, x, dt):
        r, v = kepler_j2_propagate(x[:3], x[3:], dt, self.mu, self.n_iter, self.j2, self.req)
        return jnp.concatenate([r, v])


@dataclass(frozen=True)
class Planetocentric:
    """The planetocentric arc of a patched-conic flyby: hyperbolic two-body motion about the planet (`mu` [km^3/s^2]), the state in
    planet-centred ICRF axes. `planet` is the planet's DBE-P name ("VENUS", "EARTH", "BARY:MARS"); `offset(t)`, its heliocentric ICRF state, comes
    from the scenario environment (`backend.environment`, DBE-P 0.9: the same model the planet-centred back-end is converted with) and turns the
    planetocentric state into the heliocentric one. The planet does not depend on the parameters (nominal ephemeris), so the offset changes no
    sensitivity."""
    mu: float
    n_iter: int
    planet: str
    epoch: float = 0.0        # TDB s past J2000 of the scenario start (`offset(0)`)

    def propagate(self, x, dt):
        r, v = kepler_propagate(x[:3], x[3:], dt, self.mu, self.n_iter, True)
        return jnp.concatenate([r, v])

    def offset(self, t):
        """Heliocentric ICRF state of the planet at `t` [s after the scenario start]."""
        import dbep
        from . import backend
        return backend.environment().pose(dbep.Frame(self.planet), dbep.Frame("SUN"), self.epoch + jnp.asarray(t, float)).offset


def _offset(segment, t):
    """Frame offset of a segment at time t: the heliocentric state of the centre of a planet-centred arc, zero otherwise."""
    f = getattr(segment, "offset", None)
    return jnp.zeros(6) * t if f is None else f(t)


def transition(segment, x, dt):
    """(state after dt, Phi = d state(dt) / d x) of a segment."""
    f = lambda y: segment.propagate(y, dt)
    return f(x), jax.jacfwd(f)(x)


# ------------------------------------------------------------------------------------------------------------------------ chains
@dataclass(frozen=True)
class Chain:
    """Static description of the trajectory of one body.

    A plain chain: `segment` is the motion between impulses, `i0` the position of the epoch state in the parameter vector, `impulses` a
    tuple of (j0, k) in time order: the velocity change sits at j0 .. j0 + 2 of the parameter vector and happens at time `Trajectory.t_imp[k]`.

    A **relative chain** (proximity operations) has a cached arc: `cache` is its index in `Trajectory.caches`, `base` the index of
    the body it moves relative to (a plain chain) and `cols` the positions in the parameter vector of the parameters the cache was integrated
    for, in the order of its columns (epoch state, dynamic parameters, impulses). The state is that of the base body plus the relative state
    of the cache; `segment`, `i0` and `impulses` are not used.

    A **handover** is a relative chain that also has `segment`, `i0` and `impulses`, and `arrive`, the index in `Trajectory.t_imp` of the
    arrival epoch. Before it the body moves on its own plain chain (a heliocentric Kepler arc, say); at the arrival the state relative to the
    base body, and its sensitivity to every parameter, are handed to the cache, which was integrated from that epoch. `cols` then lists
    only the columns of the cache after the epoch state (dynamic parameters, impulses): the epoch state of the cache is the handed-over one
    (the patch epoch is fixed at its nominal value).

    A **patched chain** (flyby) lists its boundaries in `bounds`, in time order: (j0, k) is an impulse as in `impulses` and (None, k) a
    **patch**, the change of central body at the fixed epoch `t_imp[k]`; `segments` gives the segment of every arc (one more than boundaries).
    A patch changes the frame offset of the state (`Planetocentric.offset`) and nothing else: the state is shifted by the difference of the
    offsets, the sensitivity of the start of the next arc is Phi @ Psi of the previous one. `impulses` then repeats the impulses of `bounds`.

    `epochs` gives the impulses whose execution time is a parameter (the time error jt, nominal 0): moving the boundary T_k composes by DBE-P
    section 12, rule 7 (J["dt"] of the arc that ends at T_k, J["t"] - J["dt"] of the arc that starts there, at its end and at every epoch
    inside it). Not for the impulses inside a cached relative arc."""
    segment: object = None
    i0: int = 0
    impulses: tuple = ()
    base: int | None = None
    cache: int | None = None
    cols: tuple = ()
    arrive: int | None = None
    base_cols: bool = False   # the cache's last 6 columns are its sensitivity to the base body's state at the start of the cache (a handover
                              # whose relative motion depends on the base body, as didi's does: design/dbep-migration.md, step G2)
    bounds: tuple = ()
    segments: tuple = ()
    epochs: tuple = ()        # ((k, jt), ...): the impulse at t_imp[k] happens at t_imp[k] + p[jt] (an execution-time error, DBE-P rule 7)

    def boundary_list(self):
        """The boundaries of a plain chain in time order, as (first parameter of the impulse or None for a patch, index into `t_imp`)."""
        return self.bounds if self.bounds else tuple(self.impulses)

    def arc_segments(self):
        """The segment of every arc (one more than boundaries)."""
        return self.segments if self.segments else (self.segment,) * (len(self.boundary_list()) + 1)

    @property
    def relative(self) -> bool:
        return self.cache is not None

    @property
    def handover(self) -> bool:
        return self.cache is not None and self.arrive is not None


@tree_util.register_pytree_node_class
class Trajectory:
    """All bodies: nominal parameters, prior factor, impulse times, one `Chain` per body and the cached arcs.

    A pytree: the arrays are the leaves, the chains are static. It can be passed through `jit` and `vmap`."""

    def __init__(self, p_nom, scale, t_imp, chains, caches=(), t_epoch: float = 0.0):
        self.p_nom, self.scale = jnp.asarray(p_nom, float), jnp.asarray(scale, float)
        self.t_epoch = float(t_epoch)                     # TDB s past J2000 of t = 0 (the scenario start): the back-ends' time scale
        self.t_imp = jnp.asarray(t_imp, float).reshape(-1)
        self.chains = tuple(chains)
        self.caches = tuple(caches)                       # cached arcs (`core.arc_cache.Trajectory`, built by the registered DBE-P builder), arrays
        n = self.p_nom.shape[0]
        for ch in self.chains:
            if ch.relative:
                if not (ch.base is not None and 0 <= ch.base < len(self.chains)) or self.chains[ch.base].relative or ch.cache >= len(self.caches):
                    raise ValueError("a relative chain needs a base body that is not itself relative, and a cached arc")
                if any(c >= n for c in ch.cols):
                    raise ValueError("a chain refers to parameters beyond the end of the parameter vector")
                if ch.arrive is not None and not 0 <= ch.arrive < self.t_imp.shape[0]:
                    raise ValueError("the arrival epoch of a handover is an index into the impulse times")
                if not ch.handover:
                    continue
            if ch.i0 + 6 > n or any(j0 + 3 > n for j0, _ in ch.impulses):
                raise ValueError("a chain refers to parameters beyond the end of the parameter vector")
            ks = [k for _, k in ch.impulses]
            if ks != sorted(ks) and not ch.bounds:
                raise ValueError("impulses of a chain must be given in time order")
            if ch.segments and len(ch.segments) != len(ch.boundary_list()) + 1:
                raise ValueError("a chain needs one segment more than it has boundaries")

    def tree_flatten(self):
        return (self.p_nom, self.scale, self.t_imp, self.caches), (self.chains, self.t_epoch)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children[:3], aux[0], children[3], aux[1])

    @property
    def n(self) -> int:
        return int(self.p_nom.shape[0])

    @property
    def n_bodies(self) -> int:
        return len(self.chains)

    # ---------------------------------------------------------------------------------------------------- the stored table
    @staticmethod
    def _boundaries(ch):
        """The boundaries of a plain chain as int32 arrays for `lax.scan`: (arc index, first impulse parameter or -1, index into t_imp, time-error
        parameter of the impulse that starts the arc or -1, time-error parameter of the impulse that ends it or -1)."""
        eps, bl = dict(ch.epochs), ch.boundary_list()
        ks = [k for _, k in bl]
        cols = (list(range(len(bl))), [-1 if j is None else j for j, _ in bl], ks, [-1] + [eps.get(k, -1) for k in ks[:-1]],
                [eps.get(k, -1) for k in ks])
        return tuple(jnp.asarray(c, jnp.int32) for c in cols)

    def _own_arcs(self, ch, p):
        """(t_arc (m+1,), x_arc (m+1, 6), psi_arc (m+1, 6, n)) of a plain chain. One `lax.scan` over the boundaries: the compiled size does not
        grow with the number of impulses (a random acceleration adds one every interval)."""
        n = p.shape[0]
        x = p[ch.i0:ch.i0 + 6]
        psi = jnp.zeros((6, n)).at[:, ch.i0:ch.i0 + 6].set(jnp.eye(6))
        if not ch.boundary_list():
            return jnp.zeros((1,)), x[None], psi[None]
        cols, three = jnp.arange(n), jnp.arange(3)

        def body(carry, b):
            x, psi, tp = carry
            a, j0, k, js, je = b
            tk = self.t_imp[k]
            if not ch.epochs:
                x, Phi = Trajectory._switch(ch, a, lambda sg: backend.arc_transition(sg, x, self.t_epoch + tp, tk - tp))   # every arc's back-end
                psi = Phi @ psi
            else:                                                # DBE-P section 12, rule 7: the arc's start moves with T_(k-1), its end with T_k
                x, Phi, Jt, Jdt = Trajectory._switch(ch, a, lambda sg: backend.arc_transition_epochs(sg, x, self.t_epoch + tp, tk - tp))
                psi = Phi @ psi + jnp.outer(Jt - Jdt, (cols == js).astype(Phi.dtype)) + jnp.outer(Jdt, (cols == je).astype(Phi.dtype))
            on = j0 >= 0                                         # an impulse (a patch has none): its velocity change and its 3 columns
            x = x.at[3:].add(jnp.where(on, jax.lax.dynamic_slice(p, (jnp.maximum(j0, 0),), (3,)), 0.0))
            psi = psi.at[3:].add(((cols[None, :] == (j0 + three)[:, None]) & on).astype(psi.dtype))
            return (x, psi, tk), (tk, x, psi)

        _, (ts, xs, ps) = jax.lax.scan(body, (x, psi, jnp.zeros(())), Trajectory._boundaries(ch))
        return jnp.concatenate([jnp.zeros((1,)), ts]), jnp.concatenate([x[None], xs]), jnp.concatenate([psi[None], ps])

    @staticmethod
    def _switch(ch, i, fn):
        """fn(segment) for the segment of arc i (traced): a direct call when the chain has one segment, else a branch per distinct segment."""
        segs = ch.arc_segments()
        distinct = []
        for sg in segs:
            if not any(sg is d for d in distinct):
                distinct.append(sg)
        if len(distinct) == 1:
            return fn(distinct[0])
        ids = jnp.asarray([next(j for j, d in enumerate(distinct) if d is sg) for sg in segs], jnp.int32)
        return jax.lax.switch(ids[i], [lambda sg=sg: fn(sg) for sg in distinct])

    def _chain_at(self, ch, arc, t):
        ta, xa, pa = arc
        i = jnp.sum(t >= ta[1:]).astype(jnp.int32)               # the arc that contains t
        if not ch.epochs:
            x, Phi = Trajectory._switch(ch, i, lambda sg: backend.arc_transition(sg, xa[i], self.t_epoch + ta[i], t - ta[i]))
            return x, Phi @ pa[i]
        x, Phi, Jt, Jdt = Trajectory._switch(ch, i, lambda sg: backend.arc_transition_epochs(sg, xa[i], self.t_epoch + ta[i], t - ta[i]))
        eps = dict(ch.epochs)                                    # rule 7 inside the arc: + J["t"] - J["dt"] in the column of the impulse that
        je = jnp.asarray([-1] + [eps.get(k, -1) for _, k in ch.boundary_list()], jnp.int32)      # starts it (moving it shortens the arc)
        n = pa.shape[-1]
        col = (jnp.arange(n) == je[i]).astype(Phi.dtype)
        return x, Phi @ pa[i] + jnp.outer(Jt - Jdt, col)

    def arcs(self, p=None):
        """For every body (tuple): (t_arc (m+1,), x_arc (m+1, 6), psi_arc (m+1, 6, n)): start time, nominal start state and sensitivity
        of the start state to ALL parameters, of every arc (arc 0 starts at the epoch, arc k at the k-th impulse). Computed once.
        A handover also carries the state relative to its base body at the arrival and the sensitivity of that to every parameter, as
        a fourth item (6, n); a relative chain without a plain part has no table of its own (its cache is the table): None."""
        p = self.p_nom if p is None else p
        out = [None if (ch.relative and not ch.handover) else self._own_arcs(ch, p) for ch in self.chains]
        for b, ch in enumerate(self.chains):
            if ch.handover:
                ta = self.t_imp[ch.arrive]
                x, Psi = self._chain_at(ch, out[b], ta)
                xb, Psib = self._chain_at(self.chains[ch.base], out[ch.base], ta)
                out[b] = (*out[b], Psi - Psib, Psib)
        return tuple(out)

    def at(self, arcs, t):
        """(x (6 N,), Psi (6 N, n)): nominal state and its sensitivity to the parameters at time t, from the stored table."""
        xs, Ps = [None] * len(self.chains), [None] * len(self.chains)
        for b, (ch, arc) in enumerate(zip(self.chains, arcs)):
            if arc is not None:
                xs[b], Ps[b] = self._chain_at(ch, arc[:3], t)
        for b, ch in enumerate(self.chains):
            if not ch.relative:
                continue
            xr, Psr = arc_cache.interpolate(self.caches[ch.cache], t)
            cols = jnp.asarray(ch.cols, jnp.int32)
            zero = jnp.zeros_like(Ps[ch.base])
            if ch.handover:                                          # the cache starts from the state handed over at the arrival
                if ch.base_cols:                                     # and from the base body's state there
                    Psi_r = Psr[:, :6] @ arcs[b][3] + zero.at[:, cols].set(Psr[:, 6:-6]) + Psr[:, -6:] @ arcs[b][4]
                else:
                    Psi_r = Psr[:, :6] @ arcs[b][3] + zero.at[:, cols].set(Psr[:, 6:])
                after = t >= self.t_imp[ch.arrive]
                xs[b] = jnp.where(after, xs[ch.base] + xr, xs[b])
                Ps[b] = jnp.where(after, Ps[ch.base] + Psi_r, Ps[b])
            else:
                xs[b], Ps[b] = xs[ch.base] + xr, Ps[ch.base] + zero.at[:, cols].set(Psr)
        return jnp.concatenate(xs), jnp.concatenate(Ps, axis=0)

    def x_and_psi(self, t):
        """One-off form of `at(arcs(), t)`."""
        return self.at(self.arcs(), t)

    def sensitivity(self, arcs, t):
        """(x, G) with G = Psi S = dx/dq: the sensitivity to the prior-normalised parameters."""
        x, Psi = self.at(arcs, t)
        return x, (Psi * self.scale[None, :] if self.scale.ndim == 1 else Psi @ self.scale)

    # ---------------------------------------------------------------------------------------------------- the state as a function of p
    def _plain_state(self, ch, t, p):
        x = p[ch.i0:ch.i0 + 6]
        if ch.boundary_list():
            def body(carry, b):
                x, tp = carry
                a, j0, k, _, je = b
                tk = self.t_imp[k] + jnp.where(je >= 0, p[jnp.maximum(je, 0)], 0.0)         # an execution-time error moves the impulse
                x = Trajectory._switch(ch, a, lambda sg: sg.propagate(x, tk - tp))
                # a patch changes the frame offset (zero when the next arc has the same segment: the same value subtracted)
                x = x + Trajectory._switch(ch, a, lambda sg: _offset(sg, tk)) - Trajectory._switch(ch, a + 1, lambda sg: _offset(sg, tk))
                x = x.at[3:].add(jnp.where(j0 >= 0, jax.lax.dynamic_slice(p, (jnp.maximum(j0, 0),), (3,)), 0.0))
                return (x, tk), (tk, x)

            _, (ts, xs) = jax.lax.scan(body, (x, jnp.zeros(())), Trajectory._boundaries(ch))
            ta_, xa_ = jnp.concatenate([jnp.zeros((1,)), ts]), jnp.concatenate([x[None], xs])
        else:
            ta_, xa_ = jnp.zeros((1,)), x[None]
        i = jnp.sum(t >= ta_[1:]).astype(jnp.int32)
        return self._switch(ch, i, lambda sg: sg.propagate(xa_[i], t - ta_[i]) + _offset(sg, t))

    def state(self, t, p):
        """State (6 N,) at time t from the parameters p. No sensitivities: a plain function that JAX can differentiate, used to check
        the matrix chain (`at`) against `jax.jacfwd` of the whole composition (the cached relative arcs enter linearly, as in `at`)."""
        out = [None if (ch.relative and not ch.handover) else self._plain_state(ch, t, p) for ch in self.chains]
        for b, ch in enumerate(self.chains):
            if not ch.relative:
                continue
            cache, cols = self.caches[ch.cache], jnp.asarray(ch.cols, jnp.int32)
            xr, Psr = arc_cache.interpolate(cache, t)
            if ch.handover:
                ta = self.t_imp[ch.arrive]
                rel0 = lambda q: self._plain_state(ch, ta, q) - self._plain_state(self.chains[ch.base], ta, q)
                if ch.base_cols:
                    base0 = lambda q: self._plain_state(self.chains[ch.base], ta, q)
                    dx = (Psr[:, :6] @ (rel0(p) - rel0(self.p_nom)) + Psr[:, 6:-6] @ (p[cols] - self.p_nom[cols])
                          + Psr[:, -6:] @ (base0(p) - base0(self.p_nom)))
                else:
                    dx = Psr[:, :6] @ (rel0(p) - rel0(self.p_nom)) + Psr[:, 6:] @ (p[cols] - self.p_nom[cols])
                out[b] = jnp.where(t >= ta, out[ch.base] + xr + dx, out[b])
            else:
                out[b] = out[ch.base] + xr + Psr @ (p[cols] - self.p_nom[cols])
        return jnp.concatenate(out)
