# gogo: becoming a DBE-P consumer

Status: plan, for review. Depends on `dbep` v0.6 and on didi steps 1 to 3 (`didi/MIGRATION.md`).

## Aim

gogo describes a scenario and computes knowledge. All dynamics come from a back-end that implements DBE-P. The legacy numerical path (own RK8 and cached sensitivities) is retired once the back-end route matches it.

## Order of work

**G0. Consumer layer on the existing numerics.** Add `dbep` as a dependency. Write `gogo/core/backend.py`: build a `StateRequest` and a `Requires` from the scenario, build the back-end, call `dbep.check`,
and bind the parameter registry to the descriptor. Wrap the *current* numerical path as a DBE-P back-end (`LegacyNumeric`) and run `dbep`'s conformance checks on it. *Done when:* the legacy path passes the conformance
suite, so that the consumer can be written and tested against a back-end we trust before didi is involved.

**G1. Composition (section 12).** Replace the cached `Psi(t)` of `core/numeric.py` by chaining `J["z"]` and `J["p"]` of steps, and by observation Jacobians from `dense(t, partials=True)`. Time-tag and boundary-epoch
derivatives follow section 12, rule 3 and rule 7. *Done when:* the golden tests pass and the observation Jacobians agree with finite differences of the whole pipeline (as in `dbep/examples/example_oscillator.py`).

**G2. Kepler arc as a back-end.** The analytic Kepler / patched-conic arc becomes a back-end honouring the same `StateRequest`, so that it can be compared with the numeric back-end (conformance) and swapped. Decision to confirm:
it lives in didi (all back-ends in one place, gogo purely a consumer) or in gogo (it is gogo's own model). The default assumed here is didi. Mixed chains (Kepler arc then numeric arc) follow section 12, rule 6. *Done when:* a flyby scenario gives the same
knowledge through both arcs within the stated tolerance.

**G3. Switch the numeric route to didi.** Replace `LegacyNumeric` by the didi adapter. Measure: cost per scenario, memory of the dense buffer, compile time. *Done when:* the golden tests agree to the stated tolerance, the benchmark is recorded in
`docs/performance.md`, and `core/numeric.py`, `_dop853.py` and their tests are removed (or kept as a frozen oracle only if the user asks).

**G4. Latency, manoeuvre times, process noise.** Ground latency (a delay per observation), manoeuvre and boundary epochs as estimated or analysed parameters, process noise injected through slice roles (`velocity`, `position`/`velocity` pair) in the requested coordinates.

**G5. Orientation consumer.** Landmark and lidar observations through `backend.orientation(body, t, p)`: the rotation as a quaternion with `J["p"]` for the estimated orientation parameters, combined with the state sensitivities as in the spec.

## Acceptance for every step

* the golden tests agree to a tolerance written in the step's note;
* `dbep.check` passes at model construction;
* no gogo code converts states, differentiates through an integrator or carries an ephemeris for state conversion;
* the user guide and `docs/architecture.md` describe the new route; `mkdocs build --strict` passes.

## Risks

| Risk | Handling |
|---|---|
| Memory and time of `dense(partials=True)` at every quadrature node | measure in G3; request the partials only where the observation needs them (`partials` is a static flag) |
| A back-end's interpolation error enters the information matrix | state the order and error per back-end; conformance tolerance follows it |
| Conditioning of GM against position in km | registry scaling (already gogo's job) |
| Parity gap that looks like a bug in either side | the legacy oracle in G0 separates consumer bugs from back-end bugs |
