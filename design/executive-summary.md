# gogo: executive summary of how it works

gogo is a batch, information-form covariance analysis. It builds the information matrix for the whole arc from continuous-time measurement models, takes a square-root factorisation to get the parameter covariance, and maps that covariance to the state or a metric at any time. There is no sequential filter and no Riccati propagation. Everything is a JAX function, so every result is differentiable.

Code: `gogo/fast/engine.py` (model, sensitivities, information, covariance), `gogo/fast/analysis.py` (metrics, scaling), `gogo/fast/numeric.py` (RK8 arcs).

## 1. Parameters and prior normalisation

All uncertain quantities form one vector

$$
p = (x_0,\ \theta,\ \delta v_1 \dots \delta v_m,\ b_1 \dots b_K)
$$

- $x_0$: epoch state of each body (6 per body, 12 for a proximity spacecraft).
- $\theta$: dynamical parameters (GM, $C_r$, ...).
- $\delta v_j$: velocity-change impulses, three parameters each (manoeuvre execution errors, `accel_noise` intervals).
- $b_k$: shared (group) biases, where used.

gogo works with **prior-normalised** parameters $q$:

$$
p = p_\text{nom} + S\,q, \qquad q \sim \mathcal N(0, I)\ \text{a priori}
$$

$S$ is the square root of the prior covariance (it includes the impulse covariances $C_j = \sigma^2 I$, plus a gain term along the burn, or $(\sigma\,\Delta t)^2 I$ for random accelerations). The prior information on $q$ is the identity matrix, and every uncertainty is in units of prior sigma.

## 2. Mapping observations back to the epoch: the sensitivity $g$

**State transition.** To first order a change $\delta q$ of the parameters moves the state at time $t$ by

$$
\delta x(t) = \Phi(t)\,S\,\delta q, \qquad \Phi(t) = \frac{\partial x(t)}{\partial p}\Big|_{p_\text{nom}}
$$

$\Phi$ has $6N$ rows and $n$ columns: one column for every epoch-state component, dynamical parameter, impulse and bias.

- For analytic arcs (Kepler in universal variables, secular J2, the patched-conic flyby) $\Phi$ comes from forward-mode autodiff (`jax.jacfwd`) of the closed-form propagator. There is no integration and no table of $\Phi$.
- For numeric arcs (proximity operations, arcs joined by manoeuvres) it comes from the RK8 sensitivities, with the impulses entering as extra columns.

**Observable.** A measurement (range, Doppler, delta-DOR, ...) is a function $h(x(t), \text{station}(t))$ of the state. Its derivative $\partial h/\partial x$ is again obtained by autodiff, and it is nonzero only in the 6-block of the measured body (or the two blocks of an inter-body observable). The sensitivity of the measurement to the normalised epoch parameters is the chain

$$
g(t) \;=\; \frac{\partial h}{\partial q} \;=\; \frac{\partial h}{\partial x}\bigg|_{x(t)}\;\Phi(t)\;S \qquad (M \times n)
$$

with $M$ the observable dimension. This is what maps a measurement back to the epoch: a range-rate at time $t$ is a linear combination of all the parameters, with weights $g(t)$. Code: `sensitivity()`.

## 3. Information addition

**Continuous information source.** A tracking pass is not a list of samples. With sigma $\sigma$ per sample at cadence $\Delta t_s$, the information in $dt$ is

$$
d\Lambda = w\,g^\top g\,dt, \qquad w = \frac{1}{\sigma^2\,\Delta t_s}
$$

so a pass over $[a,b]$ contributes

$$
\Lambda_\text{pass} = \int_a^b w(t)\,g^\top g\,dt \;\approx\; \sum_i W_i\, g_i^\top g_i, \qquad W_i = w\,f(t_i)\,\omega_i
$$

$t_i,\omega_i$ are the Gauss–Legendre nodes and weights (`nq` per segment), and $f$ is an optional weight profile. A pass of weight $w$ at sigma $\sigma$ and a pass at $\sigma/\sqrt k$ with cadence $k\Delta t_s$ are equivalent, so only the product matters.

**Real-time and after-the-fact knowledge.** The data used from a pass are those up to $b_\text{eff} = \mathrm{clip}(t, a, b)$, where $t$ is the time asked about. A pass that has not started contributes exactly zero, and a running pass is truncated at $t$. Taking $t$ past the last pass gives the after-the-fact result.

**Per-pass bias, eliminated analytically.** A constant bias per observable component with prior variance $\sigma_b^2$ enters the measurement with weight 1. With $W = \sum_i W_i$ and the weighted mean sensitivity $\bar g = \sum_i W_i g_i / W$, eliminating the bias (an exact Schur complement) gives

$$
\Lambda_\text{pass} = \sum_i W_i\,(g_i-\bar g)^\top (g_i-\bar g) \;+\; \frac{W}{1+W\sigma_b^2}\,\bar g^\top \bar g
$$

- The scatter of $g$ about its mean is information that a constant bias cannot absorb.
- The mean direction $\bar g$ is the one a bias mimics. Its information $W$ is reduced by the factor $1/(1+W\sigma_b^2)$, so it tends to $1/\sigma_b^2$ for a long pass and to $W$ for a short one.
- It is written without subtracting large matrices, and a pass with $b_\text{eff}\le a$ gives exactly zero.

Code: `pass_information_matrix`.

**Events.** Delta-DOR sessions and images are single measurements, point masses $w_k\,g(t_k)^\top g(t_k)$.

**Total information.** The prior is the identity, so

$$
\Lambda(t) = I + \sum_\text{passes} \Lambda_\text{pass}(t) + \sum_\text{events} w_k\,g_k^\top g_k
$$

Code: `information_at`.

## 4. Covariance by square-root information

gogo does not form and invert $\Lambda$. It stacks rows whose Gram matrix is each term of $\Lambda$,

$$
R_\text{stack} = \begin{pmatrix} I \\ R_\text{passes} \\ A_\text{events} \end{pmatrix}, \qquad R_\text{stack} = Q\,R_m \ \ (\text{QR}), \qquad \Lambda = R_m^\top R_m
$$

and gets

$$
P_q = R_m^{-1} R_m^{-\top}
$$

This is numerically better than a Cholesky of $\Lambda$ and avoids an explicit large inversion. Code: `parameter_covariance_at`.

**What the sum of Gram matrices means.** Every term of $\Lambda$ is the Gram matrix $A^\top A$ of a block of rows $A$:

| Term | Rows $A$ | Gram matrix |
|---|---|---|
| prior | $I$ | $I$ |
| pass | $\sqrt{W_i}\,(g_i-\bar g)$ for each node, plus $\sqrt{W/(1+W\sigma_b^2)}\,\bar g$ (`pass_information_rows`) | $\Lambda_\text{pass}$ |
| event | $\sqrt{w_k}\,g_k$ | $w_k\,g_k^\top g_k$ |

The Gram matrix of a stack is the sum of the Gram matrices of its blocks, so $R_\text{stack}^\top R_\text{stack} = I + \sum \Lambda_\text{pass} + \sum w_k g_k^\top g_k = \Lambda(t)$. The QR therefore factorises $\Lambda(t)$ without forming it. The explicit sum $\Lambda(t)=I+\sum\Lambda_\text{pass}(t)+\sum w_k g_k^\top g_k$ is how `information_at` returns the information matrix; `parameter_covariance_at` uses the stack and the QR.

The truncation at $t$ acts the same way in both forms: a pass with $b_\text{eff}\le a$ has zero weights and zero rows, and an event after $t$ is masked to zero rows (`_events_masked`).

## 5. Mapping forward: knowledge at time $t$

The state at time $t$ is a function of the parameters, with $J(t) = \Phi(t)\,S$ ($6 \times n$):

$$
P_x(t) = J(t)\,P_q\,J(t)^\top
$$

Metrics are projections of $P_x$: RTN position, total 3σ, and so on, $S_\text{rtn}\,P_x\,S_\text{rtn}^\top$. Code: `state_covariance_from`, `knowledge_rtn_at`.

## 6. Dropped passes and the ranking of passes by importance

Code: `gogo/fast/analysis.py`. All of it is evaluated at one epoch $t$ from the completed passes and the events up to $t$.

**Compressing each pass once.** The passes are independent blocks of information. For every pass $k$ the rows $A_k$ are computed once (data to the pass end) and compressed by a QR to an $n\times n$ factor $R_k$ with $R_k^\top R_k = \Lambda_k$. This is the only expensive step, and it does not depend on which passes are kept (`prepare`).

**Dropping a pass = scaling its factor.** A pass (or a *group* of engine passes that are lost together, for example the range and the Doppler of one window) gets a mask $m_k\in[0,1]$, with 1 = kept and 0 = lost. Scaling $R_k$ by $\sqrt{m_k}$ scales its information by $m_k$:

$$
\Lambda(m) = I + \sum_k m_k\,\Lambda_k + \sum_\text{events} w\,g^\top g
$$

Each scenario is one QR of the small stack $[\,I;\ \sqrt{m_1}R_1;\ \dots;\ \sqrt{m_K}R_K;\ \text{events}\,]$, followed by

$$
P_q(m) = R_m^{-1}R_m^{-\top}, \qquad P_\text{pos}(m) = J_\text{pos}\,P_q(m)\,J_\text{pos}^\top
$$

with $J_\text{pos}$ the $3\times n$ position block of $J(t)$. The metrics (line of sight, sky plane, R, T, N, total $=\sqrt{R^2+T^2+N^2}$) are read from $P_\text{pos}$. No trajectory or sensitivity is recomputed per scenario, and thousands of scenarios are one `vmap` (`knowledge_for_masks`).

**Every way of losing $j$ passes.** `enumerate_dropouts(order=j)` evaluates all $\binom{G}{j}$ masks, for $G$ groups, together with the baseline of all passes kept.

**Ranking by importance (cost of loss).** `rank_passes` drops each pass in turn and measures

$$
c_k = \frac{\text{metric}(m = 1-e_k)}{\text{metric}(m = 1)} - 1
$$

The passes are ordered by decreasing $c_k$, so the first is the one that hurts most when lost.

**First-order ranking.** `marginal_values` gives $\partial\,\text{metric}/\partial m_k$ at $m=1$ by autodiff through the QR and the triangular solve. It is the first-order version of the drop-one cost, and it is possible because the mask is a continuous weight.

**Greedy selection (which passes to protect first).** `greedy_selection` starts from the prior alone ($m=0$) and adds, one at a time, the pass that lowers the metric most, recording the metric after each addition. The order depends on what is already chosen, so it can differ from the drop-one ranking. A pass that duplicates information already present is valuable to lose but poor to add. Use drop-one to see what a failure costs and greedy to decide what to protect when the number of passes is limited.

**Random availability.** `monte_carlo_dropout` draws a Bernoulli mask for each group with availability $p$ (a scalar or one value per group). It returns the knowledge for $n$ draws and the number of passes kept; `summarize` gives the mean, the quantiles and $P(\text{metric}>\text{threshold})$.

Dropping is exact, not linearised. The bias of a pass is eliminated inside that pass, so losing the pass removes its information and its bias together, and the blocks stay additive.

## 7. Differentiability

Steps 2–6 are pure JAX functions (static Newton iteration counts, quadrature in place of sampling, continuous pass times), so the gradient of any knowledge metric with respect to pass start, end, duration, noise level or manoeuvre timing is exact. The schedule optimiser and `noise_scaling` use it.

## Where to look

| Topic | Location |
|---|---|
| Continuous information, quadrature | `docs/principles/continuous.md`, `gogo/fast/engine.py` |
| Sensitivities, dynamics models | `docs/principles/dynamics.md`, `gogo/fast/numeric.py` |
| Biases | `docs/principles/biases.md` |
| Dropped passes, ranking, greedy, Monte Carlo | `gogo/fast/analysis.py` (`prepare`, `enumerate_dropouts`, `rank_passes`, `marginal_values`, `greedy_selection`, `monte_carlo_dropout`) |
| Impulses (manoeuvres, `accel_noise`) | `manoeuvre_list` in `gogo/fast/engine.py`, `docs/examples/manoeuvre_and_process_noise_demo.md` |

## Limits

- No sequential filter and no Riccati propagation.
- Process noise is discrete impulses, not a continuous spectral density.
- A flyby with manoeuvres or random accelerations is not supported yet.
