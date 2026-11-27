# Accuracy: the square-root form

## Normal equations are not enough

The information matrix $\Lambda$ of a deep-space pass is extremely ill-conditioned: the plane-of-sky
information is the *within-pass variation* of $g$, about 1e-13 of its mean outer product. Right after the first
pass the condition number is about 2e14, and a float64 solve through $\Lambda^{-1}$ (the Phase 0 reference
too) is off by 6e-3 there. gogo therefore never forms $\Lambda$ for the solution.

## Square-root information

Every pass, event and the prior contribute **rows** $R_k$ with $R_k^\top R_k = \Lambda_k$: for a pass the rows
$\sqrt{W_i}\,(g_i-\bar g)$ plus one bias row (see [Biases](biases.md)). All rows are stacked and one **QR
factorisation** gives a triangular $R$, and the parameter covariance is $P_q = R^{-1}R^{-\top}$. Squaring the
information is avoided, so the effective condition number is the square root. Results are stable to ~1e-13
whatever the number of quadrature nodes.

## Why not cumulative integrals

The first design (kept in `ROADMAP.md` for the record) cached the cumulative integrals $M(t)=\int w g^\top g\,dt$ and
differenced them to get any pass window cheaply. It was abandoned: differencing cumulative sums destroys the
1e-13 plane-of-sky signal in float64. The implemented method **centres inside each pass** and keeps rows; it costs
little and keeps the accuracy.

## 50-digit baseline

`gogo.reference.covariance_mp` repeats the calculation with 50-digit arithmetic (mpmath) and an explicit, slow
formulation. Where the problem is ill-conditioned (the epoch right after the first pass) it is the
trusted baseline. The engine agrees with it to ~5e-6 (limited by the midpoint rule of that reference).

## Known corner

The gradient of the knowledge with respect to the end of a pass of *exactly* zero length is reported as zero
(the square-root form has a non-differentiable point there). The gradient is exact everywhere else.
