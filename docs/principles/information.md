# The information form

gogo computes the **covariance of the estimated state** that a weighted least-squares orbit determination would
give, without ever generating or fitting measurements. For a linearised problem, the covariance depends only
on *where* and *how well* the spacecraft is measured, not on the measured values. That is what makes it fast
and differentiable.

## Parameters and prior

The estimated parameters $p$ are the epoch state of each body (6 per body), plus optional extras
(manoeuvre velocity changes, shared biases; see [Biases](biases.md)). They are linearised about a nominal
solution $p_\text{nom}$, and gogo works in **prior-normalised parameters**

$$
p = p_\text{nom} + S\,q ,\qquad S S^\top = P_0 ,
$$

where $P_0$ is the a-priori covariance (a diagonal built from `prior_sigma`, or
from Kepler-element sigmas, or a full 6x6 matrix). In these coordinates the prior information is the identity,
so every number involved has a natural size and the conditioning problems of mixing km and km/s disappear.

## Information

Every measurement adds information. With sensitivities $g(t)=\partial h/\partial q$ (how the observable at time $t$
changes with the parameters, see [Dynamics](dynamics.md)), the information accumulated up to time $T$ is

$$
\Lambda(T) \;=\; I \;+\; \sum_{\text{passes}} \int w(t)\, g(t)^\top g(t)\, dt \;+\; \sum_{\text{events}} w_k\, g(t_k)^\top g(t_k) .
$$

The first term is the prior, the integral is the continuous tracking (see [Continuous models](continuous.md)
and [Weights](weights.md)), the sum is the discrete events. The covariance of the parameters is
$\Lambda^{-1}$, and the covariance of the state at any epoch $t$ is

$$
P(t) \;=\; \Phi(t)\, S\, \Lambda^{-1} S^\top \Phi(t)^\top ,
$$

with $\Phi$ the state transition matrix from the epoch. Because the parameters are estimated at the
epoch and mapped to $t$, the result is a **filter-like view** when only data up to $t$ is included
(the knowledge you have *at* $t$); `evolution` computes exactly that, passing through epochs inside a pass
using the data of the pass up to $t$.

!!! note "What is a linear covariance analysis, and what is it not?"
    The result is the Cramér–Rao style covariance of the linearised problem: it assumes the model is correct,
    errors are Gaussian, and the nominal trajectory is close to the truth. It tells you the *formal* knowledge,
    the right quantity for scheduling and sensitivity studies. It does not include unmodelled error sources
    unless you add them as parameters ([biases](biases.md), [process noise](../guide/phase5.md)).

## The filter, smoother and predictor views

- **Filter** (default): knowledge at $t$ from data up to $t$.
- **Smoother**: the same parameters, all data. Since parameters sit at the epoch, this is the covariance
  of the epoch state after the last pass, then mapped to any $t$ by $\Phi$. Use `scn.covariance(t)` with
  `t` after the last pass, or evolve and look at the end.
- **Predictor**: the filter covariance at the end of tracking mapped forward with $\Phi$: the same
  formula evaluated at later epochs with no new data.

## Gradients

Everything is a JAX pure function of float64 arrays, so derivatives come from autodiff. For a pass window
$[a_k, b_k]$, weight $w_k$ and bias prior $\sigma_{b,k}$ the derivative of the information is

$$
\frac{\partial\Lambda}{\partial b_k} = +\,w_k\, g(b_k)^\top g(b_k)\ (\text{unbiased passes}),\qquad
\frac{\partial\Lambda}{\partial a_k} = -\,w_k\, g(a_k)^\top g(a_k),\qquad
\frac{\partial\Lambda}{\partial w_k} = \Delta\Lambda_k / w_k ,
$$

(with the bias elimination, [see below](biases.md), the expressions are the centred equivalents). gogo
does not code these formulas; it differentiates the implementation, and the tests compare the result with finite
differences. These gradients are what [`schedule_gradients`](../guide/analysis.md) reports and what the
[optimiser](../guide/optimiser.md) uses.
