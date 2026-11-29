# Worked example: one pass

This page follows **one tracking pass** through gogo, from the settings to the knowledge it produces, on a case small enough to print every
intermediate quantity. Each step gives the equation, the line of the example script that does it in plain numpy, and the engine function that does the
same thing at scale. Every number below is printed by [`examples/pass_walkthrough.py`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L1):

```
python examples/pass_walkthrough.py        # needs numpy, scipy, jax and mpmath; about 10 s
```

Read [Architecture and code map](architecture.md) first for the overall picture; this page is the same computation seen at the level of one matrix.

## The case

The Phase 0 cruise model ([`demo_model`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L747-761)): a spacecraft at 0.5 AU moving at constant velocity, one station with a rotating Earth, a prior of 1000 km and 1 m/s
per axis. One **Doppler pass** from 6 h to 10 h, 0.1 mm/s per 60 s sample (`sigma = 1e-7` km/s, `dt_ref = 60` s), with a per-pass bias of prior sigma 1 mm/s
(`sigma_bias = 1e-6`). The information rate is

\[
w=\frac{1}{\sigma^2\,\Delta t_\text{ref}}=\frac{1}{(10^{-7})^2\cdot 60}=1.6667\times10^{12}\ \ \big[1/((\text{km/s})^2\,\text{s})\big].
\]

The pass is [`Pass`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L530-564)`(station=0, observable="doppler", a=6h, b=10h, sigma=1e-7, dt_ref=60, sigma_bias=1e-6)`, and in the engine the same thing is one row of [`PassTable`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/sources.py#L26-39)
with `w`, `sb2 = sigma_bias**2` and no profile.

## Step 1: prior-normalised parameters

\[
p=p_\text{nom}+S\,q,\qquad S=\operatorname{diag}(10^3,10^3,10^3,10^{-3},10^{-3},10^{-3})\ \text{[km, km/s]},\qquad q\sim\mathcal N(0,I).
\]

In \(q\) the prior information is the identity, so every column of \(g\) below is "km/s of Doppler per one prior sigma of that parameter". Script:
[`step 1`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L47). Engine: [`_prior_factor`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/model.py#L50-64) builds \(S\); `scaled` in [`sensitivity`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L92-112) applies it.

## Step 2: nodes and weights

The integral over the pass is a Gauss-Legendre quadrature. With four nodes (`NQ = 4`, chosen only to keep the printout short; the engine default is 12):

| | node 1 | node 2 | node 3 | node 4 |
|---|---|---|---|---|
| \(t_i\) [h] | 6.2777 | 7.3200 | 8.6800 | 9.7223 |
| \(W_i=w\,f\,\omega_i\) | 4.1743e15 | 7.8257e15 | 7.8257e15 | 4.1743e15 |

and \(W=\sum W_i=2.4\times10^{16}\), which equals \(w\,(b-a)\) as it must for a constant profile \(f=1\). Script: [`step 2`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L75). Engine:
[`pass_nodes`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L121-132), which also splits the window at the knots of a weight profile, and `_gauss_legendre`.

## Step 3: sensitivities at the nodes

\[
g_i=\frac{\partial h}{\partial q}\Big|_{t_i}=\frac{\partial h}{\partial x}\,\Phi(t_i)\,S ,\qquad h=\dot\rho=\frac{(r-r_s)\cdot(v-v_s)}{\|r-r_s\|}.
\]

Printed rows (one per node, columns are the six parameters \(x,y,z,v_x,v_y,v_z\)):

```
[[ 5.8341e-05 -7.9384e-05  4.0141e-05  6.6709e-04  6.6089e-04  3.4383e-04]
 [ 5.7601e-05 -7.8580e-05  3.9902e-05  6.6751e-04  6.6032e-04  3.4412e-04]
 [ 5.6449e-05 -7.7421e-05  3.9747e-05  6.6803e-04  6.5959e-04  3.4451e-04]
 [ 5.5503e-05 -7.6536e-05  3.9759e-05  6.6842e-04  6.5904e-04  3.4481e-04]]
```

The rows are almost equal: over four hours the geometry hardly changes, and what does change (the diurnal signature as the station rotates) is the only thing that
separates the sky directions. The script differentiates \(h\) by central differences, the engine by forward-mode autodiff: [`sensitivity`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L92-112), with \(\Phi\) from
`jax.jacfwd` of [`spacecraft_state`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/proximity.py#L97-107) and \(\partial h/\partial x\) from `jax.jacfwd` of the observable ([`h_doppler`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/observables.py#L98-100)). Script: [`step 3`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L52).

!!! tip "Why the script's finite-difference step is one prior sigma"
    A much smaller step (say \(10^{-6}\) in \(q\)) puts the difference of \(h\) at the level of its round-off, and the within-pass variation of \(g\) (a few \(10^{-3}\) of \(g\)) is then wrong
    in the fourth digit, which spoils the plane-of-sky result. Over one prior sigma \(h\) is nearly linear, so the central difference is accurate. Autodiff has no such trade-off, which is one of the
    reasons the engine uses it.

## Step 4: the weighted mean and the centred sum

\[
\bar g=\frac{1}{W}\sum_i W_i\,g_i,\qquad \Lambda_\text{within}=\sum_i W_i\,(g_i-\bar g)^\top(g_i-\bar g).
\]

\(\bar g=(5.6989,\,-7.7987,\,3.9868,\,667.76,\,659.96,\,344.31)\times10^{-6}\), \(\|\bar g\|^2=1.0109\times10^{-6}\), while the largest \(\|g_i-\bar g\|^2\) is \(5.8\times10^{-12}\).
The deviations are tiny next to the mean, which is exactly why they must be computed *as deviations*: forming \(\sum W_i g_i^\top g_i\) and subtracting the mean part afterwards would lose them in float64.
Script: [`step 4`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L89).

## Step 5: the bias, by Schur complement

With the bias parameter \(b=\sigma_b q_b\) in the problem, the information in \((q,q_b)\) has the block form of [Architecture, 6.4](architecture.md#64-eliminating-a-per-pass-bias-the-schur-complement), and
marginalising \(q_b\) leaves

\[
\Lambda_\text{pass}=\Lambda_\text{within}+\frac{W}{1+W\sigma_b^2}\,\bar g^\top\bar g .
\]

Here \(W\sigma_b^2=2.4\times10^{16}\cdot10^{-12}=2.4\times10^4\), so the coefficient is \(W/(1+W\sigma_b^2)=9.9996\times10^{11}\) instead of the
\(W=2.4\times10^{16}\) of a pass without bias: **the bias removes 99.9958 % of the information in the pass-average direction**. What is left:

| term | Frobenius norm |
|---|---|
| \(\Lambda_\text{within}\) (cannot be mimicked by a constant) | 6.12e4 |
| bias-reduced mean term | 1.011e6 |

so after the bias the within-pass term is still about 6 % of the mean term, and it is the only one that constrains the directions the bias cannot absorb. Script:
[`step 5`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L97). Engine: the last line of [`pass_rows`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L153-159); the independent route in the reference is [`_component_information`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L595-605).
For a vector observable (angles, say) each component has its own bias and the same \(W\).

## Step 6: rows and QR

The engine does not keep \(\Lambda_\text{pass}\). It keeps rows \(A\) with \(A^\top A=\Lambda_\text{pass}\):

\[
A=\begin{bmatrix}\sqrt{W_1}\,(g_1-\bar g)\\ \vdots\\ \sqrt{W_4}\,(g_4-\bar g)\\ \sqrt{W/(1+W\sigma_b^2)}\;\bar g\end{bmatrix}\in\mathbb R^{5\times6},\qquad
\|A^\top A-\Lambda_\text{pass}\|/\|\Lambda_\text{pass}\|=2\times10^{-17}.
\]

The prior (the identity) is stacked above it and one QR gives the triangular factor, \(\mathcal A=\begin{bmatrix}I\\A\end{bmatrix}=QR\), \(\Lambda=R^\top R\), \(P_q=R^{-1}R^{-\top}\).
The diagonal of \(R\) is \((159.1,\ 20.06,\ 3.86,\ 128.4,\ 2.54,\ 1.15)\). \(R_{ii}^2\) is the information on parameter \(i\) if parameters \(1\dots i-1\) were known, in units of the prior
(so at least one): it is large for the first position component (\(159^2\)) and the first velocity component (\(128^2\)) and close to one for the last velocity component, which the pass hardly touches beyond the prior. Script: [`step 6`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L104). Engine:
[`pass_rows`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L153-159) (the rows), [`stacked_rows`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L173-180) (the stack) and [`parameter_covariance`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L196-200) (QR, `solve_triangular`).

## Step 7: from parameters to knowledge

\[
P_x(t)=J\,S\,P_q\,S^\top J^\top,\qquad \sigma_\text{los}=\sqrt{u^\top P_{\text{pos}}u},\qquad \sigma_\text{sky}=\sqrt{\operatorname{tr}P_\text{pos}-\sigma_\text{los}^2},
\]

with \(J\) the Jacobian \(\partial x(t)/\partial p\) (for cruise \(x=[r_0+vt,\,v]\), so \(J=\begin{bmatrix}I&tI\\0&I\end{bmatrix}\)) and \(u\) the Earth-to-spacecraft direction at \(t\). Right after the pass
(\(t=10\) h) this script gets

> \(\sigma_\text{los}=998.925\) km, \(\sigma_\text{sky}=407.034\) km, against a prior of 1000 km and \(\sqrt2\cdot1000=1414\) km.

Four hours of Doppler with a free-ish bias barely constrains the line of sight (Doppler is a velocity measurement) and cuts the plane-of-sky uncertainty by a factor of about 3.5. Script:
[`step 7`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L116). Engine: [`state_covariance_from`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L190-193), [`sigmas`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L287-294), [`knowledge_at`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/scenario.py#L167-170).

## Checks

The "truth" is 50-digit arithmetic with an explicit formulation ([`covariance_mp`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L675-716), 10 s sampling): \((\sigma_\text{los},\sigma_\text{sky})=(998.9264,\ 407.8593)\) km. Relative errors:

| route | \(\sigma_\text{los}\) | \(\sigma_\text{sky}\) |
|---|---|---|
| this script, 4 nodes | 1.3e-6 | 2.0e-3 |
| engine, 4 nodes ([`knowledge_at`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/scenario.py#L167-170), `nq=4`) | 1.3e-6 | 2.0e-3 |
| explicit bias parameter, **no Schur algebra** ([`covariance_augmented`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/reference.py#L649-668)) | 6e-8 | 4.6e-7 |

Three things to read from it. The script and the engine agree to \(10^{-8}\) in the result and \(1.3\times10^{-11}\) in \(\Lambda_\text{pass}\): they are the same computation, one with finite differences
and one with autodiff. The explicit-bias route, which never uses the centred formula, lands on the truth to \(10^{-7}\), which validates the Schur algebra of step 5. And the 2e-3 in \(\sigma_\text{sky}\) is not an error of
the method but of **four nodes**, the next section.

## How many nodes per pass?

Plane-of-sky information is the within-pass variation of \(g\), and a pass with `nq` nodes has at most `nq` independent rows (`nq-1` centred ones plus the mean). Measured against the 50-digit value:

| `nq` | error in \(\sigma_\text{los}\) | error in \(\sigma_\text{sky}\) | rank of the pass rows |
|---|---|---|---|
| 2 | 7.4e-4 | 1.79 | 2 |
| 3 | 4.9e-4 | 0.59 | 3 |
| 4 | 1.3e-6 | 2.0e-3 | 4 |
| 6 | 1.2e-9 | 2.0e-6 | 6 |
| 8 | 1.2e-9 | 2.0e-6 | 6 |
| 12 | 1.2e-9 | 2.0e-6 | 6 |

The floor of about \(2\times10^{-6}\) is the 10 s midpoint rule of the 50-digit reference, not the engine ([Validation](validation.md) quotes \(5\times10^{-6}\)). A lone pass cannot constrain
six directions with fewer than six rows, hence the large errors at `nq` of 2 and 3. A whole schedule is different, because passes at different times see different geometry and their ranks add. For 14 daily 4 h range + Doppler passes
(both with a bias), the knowledge at the end of the last pass is \((8.1237\times10^{-4},\ 4.2603)\) km at `nq=12`, and with fewer nodes:

| `nq` | change in \(\sigma_\text{los}\) | change in \(\sigma_\text{sky}\) |
|---|---|---|
| 2 | 4e-4 | 3.6e-3 |
| 3 | 2.5e-6 | 2.3e-5 |
| 4 | 3.1e-8 | 1.1e-7 |
| 6 | 6e-10 | 1e-12 |

So `nq=2` or `3` is a good trade for full schedules (the optimiser and the dropout Monte Carlo use them), but **a study with only one or two passes needs `nq` of at least 6**. Script:
[`nodes section`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L148).

## Why a QR and not the normal equations?

For this pass the normal matrix has condition number \(10^{6}\) and inverting it is fine. The picture changes with a range measurement, which pins the line of sight very tightly and
makes \(\Lambda\) badly scaled. Range + Doppler, 4 h, no bias:

| | \(\sigma_\text{los}\) | \(\sigma_\text{sky}\) |
|---|---|---|
| 50-digit | 6.5958e-3 km | 404.55 km |
| square-root form (engine, QR), relative error | 1.3e-6 | 2.0e-6 |
| inverting the normal matrix in float64, relative error | **1.1e-3** | **1.1e-3** |

with \(\operatorname{cond}\Lambda=2.4\times10^{14}\). Three orders of magnitude are lost by squaring the information; the QR works with \(\mathcal A\), whose condition number is the square root. Script:
[`conditioning section`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L171); discussion: [Accuracy](principles/accuracy.md).

## The short-pass law

With a practically free bias (\(\sigma_b=10^3\) km/s), the information of a pass is only the within-pass term, and for a short pass \(g(t)\approx g_0+g'(t-t_c)\) gives
\(\Lambda_\text{pass}\approx w\,\Delta t^3/12\;g'^\top g'\). The largest eigenvalue of \(\Lambda_\text{pass}\):

| pass length | 1 h | 2 h | 4 h |
|---|---|---|---|
| largest eigenvalue | 8.01e2 | 6.98e3 | 6.12e4 |
| ratio to the previous | | 8.71 | 8.77 |

A factor close to 8 per doubling is the \(\Delta t^3\) law (it flattens towards \(\Delta t\) for long passes). This is why pass duration is such a strong lever in the
[window sweeps](guide/analysis.md) when a per-pass bias is free. Script: [`pass-length section`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/examples/pass_walkthrough.py#L183); theory: [Biases](principles/biases.md).

## What the engine adds

Everything above is one pass, one observable, one station and a cruise model. The engine does the same with, in addition:

- **autodiff for \(g\)** instead of finite differences, through Kepler, flyby or numerically integrated dynamics ([`sensitivity`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L92-112));
- **vectorisation over passes** with `vmap` ([`pass_rows`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L153-159)) and a per-pass profile, with the window split at the knots;
- **truncation at the epoch**: the nodes of a pass in progress cover \([a,\min(b,t)]\), with the bias still one per pass;
- **compression of completed passes** to \(n\times n\) factors so that an evolution over 200 epochs costs milliseconds ([`_evolution_cov`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/information.py#L238-262));
- **events, several bodies, manoeuvres, shared biases** as extra rows or extra parameters;
- **gradients** of everything above by `jax.grad`, and **dropouts** by scaling the compressed factors ([`_one`](https://gitlab.esa.int/RuaraidhMackenzie/gogo/-/blob/main/gogo/core/analysis.py#L120-133)).

Next: [Architecture and code map](architecture.md) for the whole package, [Information form](principles/information.md) and [Accuracy](principles/accuracy.md) for the principles.
