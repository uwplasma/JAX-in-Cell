# Discretisation

## Grid

The box $[-L/2, L/2]$ is divided into $N_x$ cells of size $\Delta x = L/N_x$ with
centres $x_i = -L/2 + (i + \tfrac12)\Delta x$. Quantities live on two interleaved sets
of points in both the explicit and implicit schemes, following the Yee arrangement
{cite}`yee1966`.

* Cell centres $x_i$ carry the magnetic field $\mathbf B$ and the charge density $\rho$.
* Cell faces $x_{i+1/2}$ carry the electric field $\mathbf E$ and all three components
  of the current density $\mathbf J$.

```{figure} ../_static/figures/staggered_grid.png
:width: 100%
:alt: Staggered grid with cell centres and cell faces

Entry $i$ of a face-centred array refers to $x_{i+1/2}$. The face label for
$\rho$ in this schematic is outdated. The electrostatic solvers take
cell-centred $\rho$ and the update places the resulting $E_x$ on faces.
```

With this arrangement the two curls become centred differences of second order:

```{math}
(\nabla\times\mathbf E)_i = \left(0,\; -\frac{E_{z,i+1/2} - E_{z,i-1/2}}{\Delta x},\; \frac{E_{y,i+1/2} - E_{y,i-1/2}}{\Delta x}\right), \qquad
(\nabla\times\mathbf B)_{i+1/2} = \left(0,\; -\frac{B_{z,i+1} - B_{z,i}}{\Delta x},\; \frac{B_{y,i+1} - B_{y,i}}{\Delta x}\right).
```

The values needed beyond the first and last cell come from ghost cells whose content
depends on the boundary condition, see {doc}`boundaries`.

## Time levels

The explicit scheme is a leapfrog: velocities are known at integer times $t^n = n\Delta t$
and positions at half-integer times $t^{n+1/2}$. The fields are advanced in two half
steps so that they are available at $t^{n+1/2}$ when the particles are pushed.

```{figure} ../_static/figures/time_staggering.png
:width: 100%
:alt: Time levels of positions, velocities, fields and currents in the explicit scheme

Time levels of the explicit scheme. Each half field update uses the current of the
motion over that half step, $x^{n}\to x^{n+1/2}$ and then $x^{n+1/2}\to x^{n+1}$, so
the charge moved by the currents matches the change of $\rho$ between integer times.
```

The implicit scheme keeps positions, velocities and fields all at integer times and
uses their averages at $t^{n+1/2}$ inside the iteration, see {doc}`implicit`.

## Shape function

Charge assignment and field interpolation use the quadratic B-spline (the
"triangular-shaped cloud" of Hockney and Eastwood {cite}`hockney1988`), which spreads
each pseudo-particle over three cells:

```{math}
S_2(\xi) = \frac{1}{\Delta x}\begin{cases}
\dfrac34 - \xi^2, & |\xi| \le \dfrac12,\\[6pt]
\dfrac12\left(\dfrac32 - |\xi|\right)^2, & \dfrac12 < |\xi| \le \dfrac32,\\[6pt]
0, & \text{otherwise},
\end{cases}
\qquad \xi = \frac{x - x_i}{\Delta x}.
```

```{figure} ../_static/figures/shape_functions.png
:width: 100%
:alt: Shape functions of order 0, 1 and 2, and the S2 weights for one particle

(a) The nearest-grid-point, linear and quadratic shape functions. (b) The three
weights that $S_2$ assigns to a particle at $x_i + 0.3\,\Delta x$; they sum to one for
any position.
```

The weights are continuous together with their first derivative as the particle
crosses a cell boundary, which makes the self-force and the grid noise smaller than
with linear weighting, at the price of three grid accesses per particle instead of
two. The same $S_2$ is used to gather the fields at the particle:

```{math}
\mathbf E(x_p) = \Delta x\sum_i \mathbf E_{i+1/2}\,S_2\!\left(\frac{x_p - x_{i+1/2}}{\Delta x}\right), \qquad
\mathbf B(x_p) = \Delta x\sum_i \mathbf B_i\,S_2\!\left(\frac{x_p - x_i}{\Delta x}\right),
```

each with its own set of three points. Using one and the same kernel for deposit and
gather makes the interaction between two pseudo-particles antisymmetric, so that the
grid force conserves momentum {cite}`birdsall1991`.

## Charge deposit

The charge density at the cell centres $x_i$ is

```{math}
\rho_i = \sum_p q_p\,S_2\!\left(\frac{x_p - x_i}{\Delta x}\right),
```

with $q_p = q_s w_s$ the charge of the pseudo-particle. The part of a cloud that falls
outside the box is treated by the boundary condition: wrapped to the other end for
periodic walls, folded back onto the boundary cell for reflective walls, dropped for
absorbing walls ({doc}`boundaries`). Since the two orderings of the same computation
would give the same result, the deposit is written as a `vmap` over particles followed
by a sum over the particle axis, which is what JAX compiles well.

## Time step

The time step is set by $\Delta t = (c\,\Delta t/\Delta x)\,\Delta x/c$ with the ratio
given by `timestep_over_spatialstep_times_c`. Its constraints are collected in
{doc}`stability`.
