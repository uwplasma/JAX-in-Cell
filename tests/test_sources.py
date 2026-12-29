"""The maintained source, the wall ledger, the electrode closure and the electrostatic
model. Each test states the closed form it checks against, or the invariant that has to
hold whatever the numbers are."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random

from jaxincell import (Domain, Impacts, Simulation, Solver, Source, Species, bohm_edge, charge_balance,
                       energy_balance,
                       epsilon_0, gauss_residual, mass_electron, potential, elementary_charge as e_charge,
                       speed_of_light as c)
from jaxincell._core import apply_particle_bc, boris, deposit
from jaxincell._sources import (_flux_cdf, _flux_quantile, _volume_positions, crossing_flux, inject,
                                sample_crossing, volume_inject)
from jaxincell.sheath import densities, floating_potential, hobbs_wesson, source_density

SIGMA = np.sqrt(1.0 * e_charge / mass_electron)          # electron spread at T_e = 1 eV
DENSITY = 1e16
OMEGA_PE = np.sqrt(DENSITY * e_charge ** 2 / (epsilon_0 * mass_electron))
DEBYE = SIGMA / OMEGA_PE


def box(cells=32, length=None, steps_per_plasma_period=10.0, **domain):
    """A box a few Debye lengths across, stepped at a tenth of the plasma period."""
    length = 10 * DEBYE if length is None else length
    dt = 1.0 / (steps_per_plasma_period * OMEGA_PE)
    return Domain(length=length, cells=cells, dt_over_dx_c=dt * c / (length / cells), **domain)


def maxwellian_source(emit, density=DENSITY, **kwargs):
    return Source(density=density, vth=(np.sqrt(2) * SIGMA,) * 3, emit=emit, **kwargs)


# --- the crossing distribution -----------------------------------------------------------

def test_the_crossing_flux_is_the_closed_form_for_a_maxwellian_and_a_beam():
    """Gamma = n sigma / sqrt(2 pi) at rest, n u for a cold beam, and in between the
    drifting form n [u Phi(u/sigma) + sigma phi(u/sigma)], which reduces to both."""
    rest = maxwellian_source(4)
    assert float(crossing_flux(rest)) == pytest.approx(DENSITY * SIGMA / np.sqrt(2 * np.pi), rel=1e-12)
    beam = Source(density=DENSITY, vth=0.0, drift=(3e5, 0, 0), emit=4)
    assert float(crossing_flux(beam)) == pytest.approx(DENSITY * 3e5, rel=1e-12)
    # a drift the plane does not select on leaves the flux alone
    tangential = maxwellian_source(4).replace(drift=(0.0, 7e5, 0.0))
    assert float(crossing_flux(tangential)) == pytest.approx(float(crossing_flux(rest)), rel=1e-12)


def test_the_sampler_draws_the_flux_and_not_the_velocity_density():
    """A plane is crossed by fast particles more often, so the normal speed is Rayleigh:
    <v_n> = sigma sqrt(pi/2), <v_n^2> = 2 sigma^2, twice the variance of the Maxwellian it
    came from. The tangential components are not selected on and keep the spread their own
    component of vth asks for, which is not the normal one."""
    isotropic = maxwellian_source(8).replace(vth=(np.sqrt(2) * SIGMA,) * 3)
    v = np.asarray(sample_crossing(random.PRNGKey(0), isotropic, 200000, 1.0))
    assert np.all(v[:, 0] > 0)
    assert v[:, 0].mean() / SIGMA == pytest.approx(np.sqrt(np.pi / 2), rel=3e-3)
    assert (v[:, 0] ** 2).mean() / SIGMA ** 2 == pytest.approx(2.0, rel=5e-3)
    assert (v[:, 1] ** 2).mean() / SIGMA ** 2 == pytest.approx(1.0, rel=5e-3)
    assert abs(v[:, 1].mean()) / SIGMA < 0.01
    # the right wall sends the same distribution the other way
    left = np.asarray(sample_crossing(random.PRNGKey(0), isotropic, 5000, -1.0))
    assert np.all(left[:, 0] < 0)


def test_each_tangential_component_gets_the_spread_it_was_given():
    """vth has three components and all three are used. A reservoir spread only along the
    normal emits particles with no tangential motion at all, which in a magnetised sheath is
    a different physical inflow from an isotropic one -- and was what every source in this
    repository silently was, because the sampler used vth[0] for all three."""
    source = maxwellian_source(8).replace(vth=(np.sqrt(2) * SIGMA, 0.7 * np.sqrt(2) * SIGMA, 0.0),
                                          drift=(0.0, 1e4, -2e4))
    v = np.asarray(sample_crossing(random.PRNGKey(3), source, 100000, 1.0))
    assert v[:, 1].std() / SIGMA == pytest.approx(0.7, rel=1e-2)
    assert v[:, 2].std() == 0.0
    assert v[:, 1].mean() == pytest.approx(1e4, abs=0.02 * SIGMA)      # the tangential drift rides along
    assert np.allclose(v[:, 2], -2e4)


def test_a_reservoir_that_drifts_towards_the_plane_is_sampled_from_its_own_flux():
    """p(v) ∝ v exp[-(v-u)^2/2 sigma^2] on v > 0 has no elementary inverse, so it is sampled
    by inverting its distribution function. Shifting a Rayleigh sample by u is a different
    distribution; the two agree only at u = 0. Checked against quadrature of p itself, and at
    u = 0 against the closed form the Rayleigh branch uses."""
    sigma = SIGMA
    for ratio in (-1.0, 0.5, 2.0):
        source = Source(density=DENSITY, vth=(np.sqrt(2) * sigma,) * 3, drift=(ratio * sigma, 0, 0),
                        emit=4, model="drifting")
        v = np.asarray(sample_crossing(random.PRNGKey(5), source, 100000, 1.0))[:, 0]
        grid = np.linspace(0, max(ratio, 0) * sigma + 14 * sigma, 200001)
        weight = grid * np.exp(-(grid - ratio * sigma) ** 2 / (2 * sigma ** 2))
        norm = np.trapezoid(weight, grid)
        assert np.all(v > 0)
        assert v.mean() == pytest.approx(np.trapezoid(grid * weight, grid) / norm, rel=5e-3)
        assert (v ** 2).mean() == pytest.approx(np.trapezoid(grid ** 2 * weight, grid) / norm, rel=8e-3)
        # Gamma = n [u Phi(u/sigma) + sigma phi(u/sigma)] is the same integral, in closed form
        assert float(crossing_flux(source)) == pytest.approx(        # 1e-6 is the quadrature's
            DENSITY * norm / (np.sqrt(2 * np.pi) * sigma), rel=1e-6)   # error, not the formula's
    # and a shifted Rayleigh is not it: at u = 2 sigma the means differ by more than a spread
    shifted = SIGMA * np.sqrt(np.pi / 2) + 2 * sigma
    assert abs(shifted - v.mean()) > 0.2 * sigma


def test_the_quantile_of_the_drifting_flux_is_inverted_and_differentiated_exactly():
    """The sampler inverts F(t, a) = p by bisection, which has derivative zero: a fixed
    number of comparisons would report no sensitivity to the drift at all. The rule
    differentiates the equation instead. Value against F, derivative against a central
    difference of the bisection itself."""
    p = jnp.linspace(0.005, 0.995, 41)
    for a in (-2.0, 0.0, 0.7, 3.0):
        assert np.allclose(np.asarray(_flux_cdf(_flux_quantile(p, a), a)), np.asarray(p), atol=1e-6, rtol=0)
        step = 1e-4
        difference = float((_flux_quantile(0.37, a + step) - _flux_quantile(0.37, a - step)) / (2 * step))
        assert float(jax.grad(lambda drift: _flux_quantile(0.37, drift))(a)) == pytest.approx(
            difference, rel=1e-6)
    # at rest the quantile is the Rayleigh closed form the fast path uses
    assert np.allclose(np.asarray(_flux_quantile(p, 0.0)), np.asarray(jnp.sqrt(-2 * jnp.log(1 - p))),
                       rtol=1e-9, atol=0)


def test_a_cold_beam_carries_its_drift_and_one_pointing_outwards_is_refused():
    beam = Source(density=DENSITY, vth=0.0, drift=(3e5, 1e5, 0), emit=4)
    v = np.asarray(sample_crossing(random.PRNGKey(0), beam, 16, 1.0))
    assert np.allclose(v[:, 0], 3e5, rtol=1e-12, atol=0) and np.allclose(v[:, 1], 1e5, rtol=1e-12, atol=0)
    assert np.all(v[:, 2] == 0.0)
    assert float(crossing_flux(beam)) == pytest.approx(DENSITY * 3e5, rel=1e-12)
    with pytest.raises(ValueError, match="needs a normal drift towards the box"):
        Source(density=DENSITY, vth=0.0, drift=(-3e5, 0, 0), emit=4)
    right = Source(density=DENSITY, vth=0.0, drift=(-3e5, 0, 0), emit=4, side="right")
    assert float(crossing_flux(right)) == pytest.approx(DENSITY * 3e5, rel=1e-12)
    assert np.allclose(np.asarray(sample_crossing(random.PRNGKey(0), right, 16, -1.0))[:, 0], -3e5,
                       rtol=1e-12, atol=0)


def test_which_crossing_distribution_a_source_is_gets_decided_once_and_not_read_from_a_tracer():
    """`model` selects a branch, so it cannot be a traced leaf: inside jit every `vth` is a
    tracer, `vth != 0` is not a Python bool, and a Maxwellian source would sample a beam at
    rest and emit particles that never move. The same holds for the normal drift, which picks
    between the Rayleigh closed form and the drifting quantile. Both are fixed when the Source
    is built, and a Source built from a tracer has to say which it is."""
    warm = maxwellian_source(4)
    assert warm.model == "maxwellian" and warm.beam is False
    assert Source(density=DENSITY, vth=0.0, drift=(1e5, 0, 0), emit=4).model == "beam"
    assert Source(density=DENSITY, vth=(1e6, 0, 0), drift=(1e5, 0, 0), emit=4).model == "drifting"

    def speeds(source):
        return sample_crossing(random.PRNGKey(0), source, 64, 1.0)[:, 0]

    inside = jax.jit(speeds)(warm)
    assert float(jnp.std(inside)) > 0.1 * SIGMA                       # a beam would have none
    assert np.allclose(np.asarray(inside), np.asarray(speeds(warm)))
    with pytest.raises(ValueError, match="traced vth"):
        jax.jit(lambda vth: Source(density=DENSITY, vth=(vth, 0, 0), emit=4).model)(1e6)
    with pytest.raises(ValueError, match="traced normal drift"):
        jax.jit(lambda u: Source(density=DENSITY, vth=(1e6, 0, 0), drift=(u, 0, 0), emit=4).model)(1e5)


# --- what the source puts in --------------------------------------------------------------

def test_the_emitted_weight_is_exactly_the_prescribed_flux_and_differentiable_in_it():
    """N_emit particles of weight Gamma dt / N_emit put in exactly Gamma dt, whatever
    N_emit is, and its derivatives with respect to the reservoir density and thermal speed
    are the derivatives of Gamma: d/dn = sigma/sqrt(2 pi) dt and d/dvth = n/(2 sqrt(pi)) dt.
    A count would have neither, being an integer."""
    domain = box(particle_bc="absorbing", field_bc=("open", "absorbing"))
    steps = 5

    def emitted(density, vth):
        source = Source(density=density, vth=(vth, 0, 0), emit=7, model="maxwellian")
        species = Species("electrons", 400, -1.0, mass_electron, 0.0, source=source)
        out = Simulation(domain, [species], Solver(model="electrostatic")).run(steps, store_particles=False)
        return out.wall.injected[-1, 0, 0]

    vth = np.sqrt(2) * SIGMA
    value, grad = jax.value_and_grad(emitted, argnums=(0, 1))(DENSITY, vth)
    assert float(value) == pytest.approx(DENSITY * SIGMA / np.sqrt(2 * np.pi) * domain.dt * steps, rel=1e-12)
    assert float(grad[0]) == pytest.approx(SIGMA / np.sqrt(2 * np.pi) * domain.dt * steps, rel=1e-10)
    assert float(grad[1]) == pytest.approx(DENSITY / (2 * np.sqrt(np.pi)) * domain.dt * steps, rel=1e-10)


def flux_energy(vth, mass):
    """Mean and variance of the kinetic energy of one draw from a half-Maxwellian flux.

    The normal square is exponential, :math:`v_n^2 = 2\\sigma_x^2 E`, so it has mean
    :math:`2\\sigma_x^2` and variance :math:`4\\sigma_x^4`; each tangential square is
    :math:`\\sigma^2\\chi^2_1`, mean :math:`\\sigma^2` and variance :math:`2\\sigma^4`. The
    variance is what the scatter of a measured mean is, so a test can ask whether a difference
    is real instead of guessing a tolerance."""
    sigma = np.asarray(vth) / np.sqrt(2)
    mean = 0.5 * mass * (2 * sigma[0] ** 2 + sigma[1] ** 2 + sigma[2] ** 2)
    variance = 0.25 * mass ** 2 * (4 * sigma[0] ** 4 + 2 * sigma[1] ** 4 + 2 * sigma[2] ** 4)
    return mean, variance


def test_the_ledger_carries_the_energy_and_momentum_a_source_puts_in():
    """A budget for an open box needs what came in as well as what went out. The reservoir
    emits N particles of weight Gamma dt / N whose mean energy is the flux-Maxwellian's
    m(2 sigma_x^2 + sigma_y^2 + sigma_z^2)/2 and whose mean normal momentum is
    m sigma_x sqrt(pi/2), both per unit weight and both closed forms.

    A mean over a finite sample is compared within four standard errors of that sample, worked
    out from the variance of the same distribution rather than guessed: at 2400 draws the
    scatter alone is 1.6 %, which a tolerance of 2 % would call a defect one time in a hundred
    -- and, under the absolute tolerance `pytest.approx` keeps by default, would never call
    anything at all."""
    domain = box(cells=16, particle_bc="absorbing", field_bc=("open", "absorbing"))
    vth = (np.sqrt(2) * SIGMA, 0.6 * np.sqrt(2) * SIGMA, 0.0)
    species = Species("electrons", 20000, -1.0, mass_electron, 0.0,
                      source=Source(density=DENSITY, vth=vth, emit=60))
    steps, emit = 200, 60
    out = Simulation(domain, [species], Solver(model="electrostatic")).run(steps, store_every=steps)
    wall = jax.tree.map(lambda a: a[-1], out.wall)
    weight = float(wall.injected[0, 0])
    sigma = np.asarray(vth) / np.sqrt(2)
    assert weight == pytest.approx(DENSITY * SIGMA / np.sqrt(2 * np.pi) * domain.dt * steps, rel=1e-12, abs=0)
    mean, variance = flux_energy(vth, mass_electron)
    assert abs(float(wall.energy_injected[0, 0]) / weight - mean) < 4 * np.sqrt(variance / (steps * emit))
    # <v_n> = sigma sqrt(pi/2) with variance (2 - pi/2) sigma^2
    momentum = mass_electron * sigma[0] * np.sqrt(np.pi / 2)
    scatter = mass_electron * sigma[0] * np.sqrt((2 - np.pi / 2) / (steps * emit))
    assert abs(float(wall.momentum_injected[0, 0, 0]) / weight - momentum) < 4 * scatter
    assert abs(float(wall.momentum_injected[0, 0, 1]) / weight) < 4 * mass_electron * sigma[1] / np.sqrt(
        steps * emit)
    assert float(wall.momentum_injected[0, 0, 2]) == 0.0
    # nothing was injected through the wall the source is not on
    assert float(wall.injected[0, 1]) == 0.0 and float(wall.energy_injected[0, 1]) == 0.0


def test_an_injected_half_maxwellian_fills_the_box_to_half_the_reservoir_density():
    """Free streaming from a reservoir gives the density of the half-space behind the
    plane, n/2, uniformly: the flux Gamma = n sigma / sqrt(2 pi) divided by the mean
    inverse speed sqrt(pi/2)/sigma of the crossing distribution. The self-field is made
    negligible by a tiny reservoir density, so this tests the sampler, the entry times and
    the free flight and nothing else."""
    tiny = 1e-10 * DENSITY
    domain = box(cells=64, particle_bc="absorbing", field_bc="reflective")
    species = Species("electrons", 20000, -1.0, mass_electron, 0.0, source=maxwellian_source(20, density=tiny))
    out = Simulation(domain, [species], Solver(model="electrostatic")).run(1500, store_every=250, moments=True)
    assert float(jnp.max(jnp.abs(out.E))) < 1e-4                      # the field really is out of the way
    window = (out.moments[-1] - out.moments[-2]) / 250
    interior = np.asarray(window[0, 0, 4:-4]) / tiny
    assert interior.mean() == pytest.approx(0.5, rel=0.06)
    assert interior.std() < 0.08


def test_an_injected_particle_enters_on_a_trajectory_and_not_on_a_straight_line():
    """An emitted particle enters part-way through a step and is put in the arrays as if it
    had always been there. Streaming it freely to the end of that interval and then giving it
    the whole step's push leaves an error of order (q/m)|E| dt / v in its entry velocity, and
    a run has no way to see it. Both are checked against a closed form: a cold beam falling
    through a prescribed uniform field has n(x) = Gamma / v(x) with v^2 = v_0^2 + 2(q/m)E x,
    and one turning in a prescribed uniform B moves on a circle of radius v_0/Omega, giving
    n(x) = 2 Gamma / (v_0 sqrt(1 - (x/r)^2)) out to that radius."""
    length, cells, v0 = 1e-2, 64, 1e6
    mass = 1e4 * mass_electron            # heavy and tenuous, so its own field is nothing
    over_mass, reservoir = e_charge / mass, 1e6

    def profile(steps, external_E=None, external_B=None, dt=1.0):
        domain = Domain(length=length, cells=cells, time_step=dt, particle_bc="absorbing",
                        field_bc=("open", "absorbing"))
        beam = Species("beam", 6000, 1.0, mass, 0.0,
                       source=Source(density=reservoir, vth=0.0, drift=(v0, 0, 0), emit=20))
        out = Simulation(domain, [beam], Solver(model="electrostatic"),
                         external_E=external_E, external_B=external_B).run(
            steps, store_every=steps // 4, store_particles=False, moments=True)
        assert out.problems == ()
        return np.asarray(out.moments[-1] - out.moments[-2])[0, 0] / (steps // 4)

    x = np.asarray(Domain(length=length, cells=cells).grid) + length / 2
    field = 0.5 * v0 ** 2 / (over_mass * length)                    # doubles the kinetic energy
    n = profile(600, external_E=jnp.zeros((cells, 3)).at[:, 0].set(field), dt=length / v0 / 200)
    exact = reservoir * v0 / np.sqrt(v0 ** 2 + 2 * over_mass * field * x)
    assert np.abs(n[3:-3] / exact[3:-3] - 1).max() < 2e-4           # free streaming gives 1.1e-3

    radius = length / 3.0
    strength = v0 / (over_mass * radius)
    n = profile(480, external_B=jnp.zeros((cells, 3)).at[:, 2].set(strength),
                dt=2 * np.pi / (over_mass * strength) / 80)         # Omega dt = 0.079
    turning = (np.arange(cells) >= 3) & (x < 0.7 * radius)      # past the plane's cloud truncation
    exact = 2 * reservoir / np.sqrt(np.maximum(1 - (x / radius) ** 2, 1e-30))
    assert np.abs(n[turning] / exact[turning] - 1).mean() < 5e-3    # free streaming gives 4.0e-2


def test_the_pool_is_capacity_and_the_source_refills_the_slots_the_walls_empty():
    """An empty start is a full set of dead slots, not an empty array: the shapes never
    change. Dead slots hold no weight and no charge-to-mass ratio, deposit nothing and feel
    nothing, and the source takes the emptiest ones. The population settles where the flux
    and the residence time put it, well inside the capacity, and `overflow` stays zero."""
    domain = box(cells=32, particle_bc="absorbing", field_bc="reflective")
    species = Species("electrons", 6000, -1.0, mass_electron, 0.0,
                      source=maxwellian_source(20, density=1e-10 * DENSITY))
    sim = Simulation(domain, [species], Solver(model="electrostatic"))
    start, _ = sim.initial_state(random.PRNGKey(0))
    assert float(jnp.sum(start.w)) == 0.0 and float(jnp.sum(jnp.abs(start.qm))) == 0.0
    assert float(jnp.max(start.x[:, 0])) < -domain.length / 2       # all parked beyond the wall
    out = sim.run(1500, store_every=500, store_particles=False)
    live = np.asarray(out.state.w) > 0
    assert 1000 < live.sum() < 5000
    assert float(out.wall.overflow[-1]) == 0.0
    assert float(out.wall.overflow[-1]) == 0.0
    assert float(out.wall.arrived[-1, 0, 1]) > 0                     # and they are leaving at the far wall


def test_a_pool_too_small_says_so_instead_of_pretending():
    """With no room left the source overwrites the lightest live particle rather than
    skipping the emission or changing the flux, and reports the largest weight it
    destroyed. Silence here would be a density quietly set by the array size."""
    domain = box(cells=16, particle_bc="absorbing", field_bc="reflective")
    species = Species("electrons", 60, -1.0, mass_electron, 0.0,
                      source=maxwellian_source(20, density=1e-10 * DENSITY))
    out = Simulation(domain, [species], Solver(model="electrostatic")).run(200, store_particles=False)
    assert float(out.overflow[-1]) > 0.0
    # and saying so is not enough: a run that overwrote live particles has to be refusable in
    # one line, or every script has to remember to look
    assert len(out.problems) == 1 and "overwrote live particles" in out.problems[0]
    with pytest.raises(RuntimeError, match="Species.n is a capacity"):
        out.validate()
    # the report is a running maximum, so a run cannot look valid because it recovered later
    assert np.all(np.diff(np.asarray(out.overflow)) >= 0)
    roomy = Simulation(domain, [species.replace(n=6000)], Solver(model="electrostatic")).run(
        200, store_particles=False)
    assert roomy.problems == () and roomy.validate() is roomy


def test_active_separates_the_initial_population_from_the_capacity():
    """`n` is how many slots there are and `active` how many start filled; the filled ones
    spread over the whole box and carry density * length / active, so the physical density
    does not depend on the headroom left for a source."""
    domain = box(cells=16)
    for active in (200, 1000):
        species = Species.electrons(n=1000, active=active, density=DENSITY, vth=(SIGMA, 0, 0))
        ions = Species.ions(n=1000, active=active, density=DENSITY, mass_ratio=1e9, vth=0.0)
        state, _ = Simulation(domain, [species, ions], Solver()).initial_state(random.PRNGKey(0))
        w, x = np.asarray(state.w)[:1000], np.asarray(state.x)[:1000, 0]
        assert (w > 0).sum() == active
        assert w.sum() == pytest.approx(DENSITY * domain.length, rel=1e-12)
        assert x[w > 0].max() - x[w > 0].min() == pytest.approx(domain.length, rel=0.02)
    with pytest.raises(ValueError, match="active must be between"):
        Species.electrons(n=10, active=11, density=DENSITY)


def test_an_empty_start_is_safe_under_jit_grad_and_vmap():
    """`active=0` is how a source-driven run naturally begins: an empty box that the
    reservoir fills. Every slot is then dead, and the initial spacing and weight divide by
    `active`. Both divisions sit in the untaken branch of a `where`, so a forward run
    survives them -- but the cotangent of `where(False, inf, 0)` is NaN, and an empty start
    is exactly the configuration an optimisation over a source would use."""
    domain = box(cells=16, particle_bc="absorbing", field_bc=("open", "absorbing"))

    def field_energy(species_density, source_density):
        species = Species("electrons", 200, -1.0, mass_electron, species_density, (SIGMA, 0, 0), active=0,
                          source=maxwellian_source(4, density=source_density))
        return jnp.sum(Simulation(domain, [species], Solver(model="electrostatic")).run(8).E ** 2)

    state, _ = Simulation(domain, [Species("electrons", 200, -1.0, mass_electron, DENSITY, (SIGMA, 0, 0),
                                           active=0, source=maxwellian_source(4))],
                          Solver(model="electrostatic")).initial_state(random.PRNGKey(0))
    assert float(jnp.sum(state.w)) == 0.0                      # nothing is alive at t = 0
    assert np.all(np.isfinite(np.asarray(state.x)))
    energy = float(field_energy(DENSITY, DENSITY))
    assert np.isfinite(energy) and energy > 0                  # the source has filled some of the box
    # an empty start does not depend on the species density, and says so with a zero
    assert float(jax.grad(field_energy, argnums=0)(DENSITY, DENSITY)) == 0.0
    slope = float(jax.grad(field_energy, argnums=1)(DENSITY, DENSITY))
    assert np.isfinite(slope) and slope != 0.0
    seeds = jax.vmap(lambda seed: jnp.sum(Simulation(
        domain, [Species("electrons", 200, -1.0, mass_electron, DENSITY, (SIGMA, 0, 0), active=0,
                         source=maxwellian_source(4))],
        Solver(model="electrostatic")).run(8, seed=seed).E ** 2))(jnp.arange(3))
    assert np.all(np.isfinite(np.asarray(seeds))) and np.all(np.asarray(seeds) > 0)


# --- what the walls take out ----------------------------------------------------------------

def test_the_wall_ledger_counts_one_impact_exactly():
    """One particle of known weight and speed hits a wall that returns the fraction R of
    it. The wall then holds (1 - R) w and gives back R w, and the energy it kept is the
    difference between what arrived and what left, which a coefficient of restitution e
    reduces by the factor e^2 on the way out."""
    w, speed, R, restitution = 3.0, 2e6, 0.25, 0.8
    x = jnp.array([[0.6, 0.0, 0.0]])
    v = jnp.array([[speed, 0.0, 0.0]])
    reflection = (jnp.zeros(1), jnp.full(1, R))
    _, v_out, w_out, _, (arrived, kept, _, _) = apply_particle_bc(
        x, v, jnp.full(1, w), jnp.ones(1), (1.0, 1.0, 1.0), (2, 2), (1.0, restitution), reflection, 0.1)
    assert float(arrived[1, 0]) == pytest.approx(w) and float(arrived[0, 0]) == 0.0
    assert float(kept[1, 0]) == pytest.approx((1 - R) * w)
    assert float(w_out[0]) == pytest.approx(R * w)
    assert float(v_out[0, 0]) == pytest.approx(-restitution * speed)
    mass = mass_electron
    energy_in = 0.5 * mass * speed ** 2 * w
    energy_out = 0.5 * mass * (restitution * speed) ** 2 * (R * w)
    assert float(arrived[1, 0]) * 0.5 * mass * speed ** 2 == pytest.approx(energy_in, rel=1e-12, abs=0)
    assert float((arrived - kept)[1, 0]) * 0.5 * mass * (restitution * speed) ** 2 == pytest.approx(
        energy_out, rel=1e-12, abs=0)


def test_the_impact_spectrum_is_the_crossing_distribution_and_sums_to_the_fluence():
    """An impact spectrum is a record of crossings, not a snapshot of who is near the wall.
    A steady free-streaming reservoir delivers its own crossing distribution to the far wall,
    so the spectrum has two closed forms to meet: a mean energy of 2 T_e for an isotropic
    reservoir, and the cosine law, p(theta) = sin 2theta, for the incidence. Summing the
    accumulator over its bins has to give back the fluence exactly, or an entry has been
    counted twice or dropped."""
    domain = box(cells=32, particle_bc="absorbing", field_bc="reflective")
    bins = Impacts(energy_max=8 * e_charge, energy_bins=16, angle_bins=9)
    species = Species("electrons", 20000, -1.0, mass_electron, 0.0,
                      source=maxwellian_source(20, density=1e-10 * DENSITY))
    out = Simulation(domain, [species], Solver(model="electrostatic"), impacts=bins).run(
        1200, store_every=300, store_particles=False)
    assert float(jnp.max(jnp.abs(out.E))) < 1e-4                  # the field is out of the way
    spectrum = np.asarray(out.wall.spectrum)
    window = spectrum[-1] - spectrum[-2]                          # the last quarter of the run
    arrived = np.asarray(out.wall.arrived)
    assert window[0, 1].sum() == pytest.approx(float(arrived[-1, 0, 1] - arrived[-2, 0, 1]), rel=1e-12)
    assert window[0, 0].sum() == 0.0                              # nothing turns round to reach the source plane
    right = window[0, 1]
    assert right[-1].sum() / right.sum() < 0.01                   # 8 T_e is above almost everything
    centres = (np.arange(16) + 0.5) * float(bins.energy_max) / 16
    mean = (right[:-1].sum(axis=1) * centres).sum() / right[:-1].sum()
    assert mean / e_charge == pytest.approx(2.0, rel=0.02)        # m(2 sigma_x^2 + sigma_y^2 + sigma_z^2)/2
    edges = np.arange(10) * (np.pi / 2 / 9)
    assert np.allclose(right.sum(axis=0) / right.sum(), np.diff(-0.5 * np.cos(2 * edges)), atol=0.01)
    theta = 0.5 * (edges[:-1] + edges[1:])
    assert np.degrees((right.sum(axis=0) / right.sum() * theta).sum()) == pytest.approx(45.0, abs=1.0)


def test_a_spectrum_whose_range_is_too_small_says_so_in_its_overflow_bin():
    """Everything above `energy_max` goes to one extra bin rather than into the last resolved
    one, so a range that was chosen too small is visible instead of piling up on the end."""
    domain = box(cells=16, particle_bc="absorbing", field_bc="reflective")
    species = Species("electrons", 8000, -1.0, mass_electron, 0.0,
                      source=maxwellian_source(20, density=1e-10 * DENSITY))
    narrow = Impacts(energy_max=0.5 * e_charge, energy_bins=4)
    wide = Impacts(energy_max=40 * e_charge, energy_bins=4)
    fractions = []
    for bins in (narrow, wide):
        out = Simulation(domain, [species], Solver(model="electrostatic"), impacts=bins).run(
            600, store_every=600, store_particles=False)
        spectrum = np.asarray(out.wall.spectrum)[-1, 0, 1]
        assert spectrum.sum() == pytest.approx(float(out.wall.arrived[-1, 0, 1]), rel=1e-12)
        fractions.append(spectrum[-1].sum() / spectrum.sum())
    assert fractions[0] > 0.5 and fractions[1] < 1e-3


def test_the_wall_energy_of_a_relativistic_impact_is_the_relativistic_one():
    """m v^2/2 is not the kinetic energy of a particle at 0.9 c; (gamma - 1) m c^2 is, and
    it is three times larger. The ledger takes it from the carried momentum as
    m|u|^2/(gamma + 1), which is the same number written so that a slow particle does not
    lose it to the difference of two large ones."""
    speed, density = 0.9 * c, 1e-3            # a density low enough that the self-field is nothing
    gamma = 1 / np.sqrt(1 - 0.81)
    domain = Domain(length=1.0, cells=8, time_step=0.4 / c, particle_bc="absorbing", field_bc="reflective")
    species = Species("electrons", 1, -1.0, mass_electron, density,
                      x=np.array([[0.4, 0.0, 0.0]]), v=np.array([[speed, 0.0, 0.0]]))
    sim = Simulation(domain, [species], Solver(model="electrostatic", relativistic=True))
    wall = jax.tree.map(lambda a: a[-1], sim.run(3, store_every=3).wall)
    arrived = float(wall.arrived[0, 1])
    assert arrived == pytest.approx(density * domain.length, rel=1e-12)
    assert float(wall.energy_in[0, 1]) / arrived == pytest.approx(
        (gamma - 1) * mass_electron * c ** 2, rel=1e-9, abs=0)
    assert float(wall.energy_in[0, 1]) / arrived / (0.5 * mass_electron * speed ** 2) == pytest.approx(
        (gamma - 1) / (0.5 * 0.81), rel=1e-9)              # 3.19 times the Newtonian value
    assert float(wall.momentum[0, 1, 0]) / arrived == pytest.approx(
        gamma * mass_electron * speed, rel=1e-9, abs=0)
    # and the same expression is the Newtonian one when nothing is relativistic
    slow = Simulation(domain.replace(time_step=0.4 / c), [species.replace(v=np.array([[1e5, 0.0, 0.0]]))],
                      Solver(model="electrostatic"))
    state, extra = slow.initial_state(random.PRNGKey(0))
    assert float(slow._kinetic(extra[0], jnp.array([[1e5, 0.0, 0.0]]))[0]) == pytest.approx(
        0.5 * mass_electron * 1e10, rel=1e-12, abs=0)


def test_the_wall_charge_and_energy_add_up_over_a_run():
    """Everything a wall took is what arrived minus what went back, species by species and
    wall by wall, and the charge on the collector is the sum of the collected weights times
    the charges. Nothing is lost between the two."""
    domain = box(cells=32, particle_bc=("thermal", "absorbing"), field_bc=("reflective", "absorbing"))
    electrons = Species.electrons(n=4000, density=DENSITY, vth=(np.sqrt(2) * SIGMA, 0, 0), reflection=(0.0, 0.3))
    ions = Species.ions(n=4000, density=DENSITY, mass_ratio=400.0, electrons=electrons)
    out = Simulation(domain, [electrons, ions], Solver(model="electrostatic")).run(200, store_every=50)
    wall = jax.tree.map(lambda a: a[-1], out.wall)
    arrived, collected = np.asarray(wall.arrived), np.asarray(wall.collected)
    assert np.all(collected <= arrived + 1e-9) and np.all(collected >= -1e-9)
    assert collected[0, 1] == pytest.approx(0.7 * arrived[0, 1], rel=1e-9)     # keeps 1 - R of every impact
    assert collected[1, 1] == pytest.approx(arrived[1, 1], rel=1e-12)          # ions are not reflected
    # the collector returns the fraction R of each impact at the same speed, so it never
    # gives back more than it received
    energy_in, energy_out = np.asarray(wall.energy_in), np.asarray(wall.energy_out)
    assert np.all(energy_out[:, 1] <= energy_in[:, 1] + 1e-30)
    charge = np.asarray(wall.charge([s.charge_si for s in (electrons, ions)]))
    assert charge[1] == pytest.approx(e_charge * (collected[1, 1] - collected[0, 1]), rel=1e-12)


def test_a_thermal_wall_is_a_heat_bath_and_the_ledger_says_so():
    """The energy a wall returns is the energy of the particle it re-emitted, which at a
    thermal wall is a fresh draw from its own half-Maxwellian flux and not the bounce that
    preceded the redraw. Recorded before the redraw -- as it was -- restitution one makes
    energy_in and energy_out identical and the wall appears to exchange exactly nothing,
    which is not a measurement. What it actually returns, per unit weight, is
    m(2 sigma_x^2 + sigma_y^2 + sigma_z^2)/2, whatever arrived."""
    domain = box(cells=32, particle_bc=("thermal", "absorbing"), field_bc=("reflective", "absorbing"))
    n, vth = 60000, (np.sqrt(2) * SIGMA, SIGMA, 0.0)
    electrons = Species.electrons(n=n, density=DENSITY, vth=vth)
    out = Simulation(domain, [electrons], Solver(model="electrostatic")).run(300, store_every=300)
    wall = jax.tree.map(lambda a: a[-1], out.wall)
    arrived, out_energy = float(wall.arrived[0, 0]), float(wall.energy_out[0, 0])
    expected, variance = flux_energy(vth, mass_electron)
    impacts = arrived / (DENSITY * float(domain.length) / n)       # how many draws the mean is over
    assert impacts > 1000 and float(wall.collected[0, 0]) == 0.0   # a thermal wall keeps nothing
    assert abs(out_energy / arrived - expected) < 4 * np.sqrt(variance / impacts)
    assert abs(out_energy / float(wall.energy_in[0, 0]) - 1) > 0.02   # not the specular energy
    # and it pushes: what arrived less what left, in the direction the wall is driven
    assert float(wall.momentum[0, 0, 0]) < 0


def test_a_reflecting_wall_would_hold_a_particle_for_ever_without_a_floor():
    """Returning the fraction R of each impact leaves R^k after k of them, which never
    reaches zero, so the slot is never free for a source to refill. Below `min_weight`
    times the emitted weight the wall keeps the remainder; the charge goes on the ledger,
    so nothing is lost, and the slot comes back."""
    domain = box(cells=16, particle_bc="absorbing", field_bc="reflective")
    source = maxwellian_source(10, density=1e-10 * DENSITY)
    weights, cost = {}, {}
    for name, floor in (("floor", 1e-2), ("none", 0.0)):
        species = Species("electrons", 12000, -1.0, mass_electron, 0.0, reflection=0.5,
                          source=source.replace(min_weight=floor))
        out = Simulation(domain, [species], Solver(model="electrostatic")).run(600, store_particles=False)
        live = np.asarray(out.state.w)
        weights[name] = (live > 0).sum()
        assert float(out.overflow[-1]) == 0.0
        total = np.asarray(out.wall.collected)[-1].sum() + live.sum()
        assert total == pytest.approx(float(np.asarray(out.wall.injected)[-1].sum()), rel=1e-9)
        cost[name] = float(np.asarray(out.wall.truncated)[-1].sum() / np.asarray(out.wall.collected)[-1].sum())
    assert weights["floor"] < weights["none"]
    # what the cutoff cost is on the ledger, not assumed to be nothing
    assert cost["none"] == 0.0
    assert 1e-4 < cost["floor"] < 5e-2


def test_the_cutoff_budget_falls_with_the_cutoff():
    """`min_weight` truncates the last part of an orbit, and how much is a choice. The weight a
    wall takes for that reason rather than by its reflection law is on the ledger, and it falls
    with the cutoff, so a run can be refined until the budget is below whatever it is being
    compared against instead of hoping that it is."""
    domain = box(cells=16, particle_bc="absorbing", field_bc="reflective")
    source = maxwellian_source(10, density=1e-10 * DENSITY)
    budget = []
    for floor in (1e-1, 1e-2, 1e-3):
        species = Species("electrons", 20000, -1.0, mass_electron, 0.0, reflection=0.5,
                          source=source.replace(min_weight=floor))
        out = Simulation(domain, [species], Solver(model="electrostatic")).run(600, store_particles=False)
        assert out.problems == ()
        budget.append(float(np.asarray(out.wall.truncated)[-1].sum()
                            / np.asarray(out.wall.collected)[-1].sum()))
    assert budget[0] > budget[1] > budget[2] > 0.0
    assert budget[2] < 0.1 * budget[0]


# --- the electrical boundary -----------------------------------------------------------------

def test_the_collector_field_is_the_charge_it_holds_and_the_clouds_reaching_past_it():
    """E_x at the conductor face is -sigma_w/eps_0, and sigma_w is the charge the ledger says
    the collector has taken **plus** the part of the live clouds that reaches past it. A cloud
    is one and a half cells wide and so crosses the wall before its centre does; left out of
    both the volume and the surface, that part is simply gone."""
    domain = box(cells=48, particle_bc="absorbing", field_bc=("open", "absorbing"))
    electrons = Species("electrons", 4000, -1.0, mass_electron, 0.0,
                        source=maxwellian_source(10, density=1e-3 * DENSITY))
    ions = Species("ions", 4000, 1.0, 400 * mass_electron, 0.0,
                   source=Source(density=1e-3 * DENSITY, vth=0.0, drift=(0.2 * SIGMA, 0, 0), emit=10))
    sim = Simulation(domain, [electrons, ions], Solver(model="electrostatic"))
    out = sim.run(400, store_every=100)
    collected = np.asarray(out.wall.collected)[:, :, 1] @ np.array([-e_charge, e_charge])
    # Use the physical integer-time positions of the final charge deposit.
    overlap = float(sim._overlap_charge(out.x[-1], out.weight[-1])[1])
    assert np.asarray(out.E[:, -1, 0])[-1] == pytest.approx(-(collected[-1] + overlap) / epsilon_0, rel=1e-10)
    assert abs(overlap / collected[-1]) > 1e-4        # and it is not a rounding-sized correction


def test_a_sheet_crossing_the_collector_takes_its_whole_charge_with_it():
    """The deposited part and the part beyond the wall partition a particle exactly, at every
    sub-cell offset, and the field inside does not notice the crossing. Without the second
    part the two together swing between a half and one and a half of a particle, and the field
    at an interior face jumps by half a particle's worth the moment the centre crosses."""
    length, cells, dt = 1.0, 20, 1e-9
    dx = length / cells
    box_only = Domain(length=length, cells=cells, time_step=dt, particle_bc="absorbing",
                      field_bc=("open", "absorbing"))
    sheet = Species("sheet", 1, 1.0, 1e-10, 1.0 / e_charge,        # q w = 1 C/m^2, heavy and slow
                    x=np.array([[-length / 2 + 0.2, 0.0, 0.0]]), v=np.array([[0.04 * dx / dt, 0.0, 0.0]]))
    sim = Simulation(box_only, [sheet], Solver(model="electrostatic"))
    # the two parts of one particle, at forty sub-cell offsets through the wall
    for offset in np.linspace(-3.0, 0.0, 40):
        x = jnp.array([[length / 2 + offset * dx, 0.0, 0.0]])
        w = jnp.array([1.0 / e_charge])
        volume = float(jnp.sum(deposit(x[:, 0], jnp.array([e_charge]) * w, box_only.grid[0], dx,
                                       cells, box_only.particle_bc)) * dx)
        assert volume + float(sim._overlap_charge(x, w)[1]) == pytest.approx(1.0, rel=1e-12, abs=0)
    # and the field of the sheet at an interior face, as it approaches and crosses
    # the leftmost face, which the sheet starts to the right of and never returns past: every
    # charge in the box is between it and the collector, so its field is -1/eps_0 throughout
    out = sim.run(460, store_every=1)
    weight, field = np.asarray(out.weight)[:, 0], np.asarray(out.E)[:, 0, 0]
    crossing = int(np.argmax(weight == 0))
    assert 0 < crossing < len(weight) - 1                       # it really did cross, inside the run
    assert field[0] == pytest.approx(-1.0 / epsilon_0, rel=1e-12)
    assert np.ptp(field) < 1e-9 * abs(field[0])                 # half a particle would be 50 %
    assert field[crossing] == pytest.approx(field[crossing - 1], rel=1e-12)


def test_the_current_a_floating_collector_closes_on_is_the_real_one():
    """Ampere's law makes the total current uniform across a one-dimensional box, so
    J + eps0 dE/dt is the current in the external circuit. A floating collector is connected
    to nothing, so it vanishes -- at every face, not only at the wall. The continuity current
    is closed on the rate at which the electrode's charge changes, which is what makes that
    true; anchored at zero, as it was, the residual is six tenths of the current's own size
    and J is an internal transport measured from the source plane rather than a current."""
    domain = box(cells=48, particle_bc="absorbing", field_bc=("open", "absorbing"))
    electrons = Species("electrons", 12000, -1.0, mass_electron, DENSITY, (np.sqrt(2) * SIGMA,) * 3,
                        active=3000, sampling="low_noise", source=maxwellian_source(12, density=1.1149 * DENSITY))
    ions = Species("ions", 12000, 1.0, 1836 * mass_electron, DENSITY, 0.0, (0.2 * SIGMA, 0, 0),
                   active=3000, sampling="low_noise",
                   source=Source(density=DENSITY, vth=0.0, drift=(0.2 * SIGMA, 0, 0), emit=12))
    out = Simulation(domain, [electrons, ions], Solver(model="electrostatic")).run(
        200, store_every=1, store_particles=False)
    assert out.problems == ()
    J, E = np.asarray(out.J)[:, :, 0], np.asarray(out.E)[:, :, 0]
    residual = J[1:] + epsilon_0 * (E[1:] - E[:-1]) / float(domain.dt)
    assert np.abs(residual).max() < 1e-12 * np.abs(J[1:]).max()


def test_the_implicit_scheme_refuses_the_open_plane():
    """It carries no surface charge, so there is nothing to close the continuity current on."""
    with pytest.raises(ValueError, match="carries no surface charge"):
        Simulation(box(field_bc=("open", "absorbing"), particle_bc="absorbing"),
                   [Species.electrons(n=64, density=DENSITY, vth=(SIGMA, 0, 0))],
                   Solver(algorithm="implicit"))


def test_the_electrode_closure_and_a_symmetry_plane_agree_when_nothing_crosses():
    """With a wall that returns every particle on the left, the charge the collector has
    taken is all the charge the box has lost, so closing the field on that charge and
    closing it on E_x = 0 at a symmetry plane are the same problem. They agree to the
    charge the deposit truncates at the walls, which falls with the cell size."""
    errors = []
    for cells in (32, 64, 128):
        fields = []
        for field_bc in (("reflective", "absorbing"), ("open", "absorbing")):
            domain = box(cells=cells, particle_bc=("reflective", "absorbing"), field_bc=field_bc)
            electrons = Species.electrons(n=8000, density=DENSITY, vth=(np.sqrt(2) * SIGMA, 0, 0), sampling="low_noise")
            ions = Species.ions(n=8000, density=DENSITY, mass_ratio=400.0, vth=0.0, sampling="low_noise")
            out = Simulation(domain, [electrons, ions], Solver(model="electrostatic")).run(300, store_particles=False)
            fields.append(np.asarray(out.E[-1, :, 0]))
        errors.append(np.max(np.abs(fields[0] - fields[1])) / np.max(np.abs(fields[0])))
    assert errors[-1] < 0.02 and errors[-1] < errors[0]


def test_an_open_plane_needs_a_collector_opposite():
    with pytest.raises(ValueError, match="open"):
        box(field_bc="open")
    with pytest.raises(ValueError, match="open"):
        box(field_bc=("absorbing", "open"))


# --- the electrostatic model -------------------------------------------------------------------

def test_the_electrostatic_model_leaves_the_transverse_fields_alone_but_keeps_the_motion():
    """An electrostatic run solves dE_x/dx = rho/eps_0 and nothing else: no transverse
    self-field is evolved and no transverse current is deposited. All three velocity
    components remain, and an external magnetic field turns them as it always did, at the
    gyro-frequency."""
    field = 0.05
    B = jnp.zeros((16, 3)).at[:, 2].set(field)
    omega_c = e_charge * field / mass_electron
    electrons = Species.electrons(n=200, density=1e6, vth=0.0, drift=(0.0, 1e5, 0.0), sampling="low_noise")
    domain = box(cells=16, steps_per_plasma_period=200.0)
    out = Simulation(domain, [electrons], Solver(model="electrostatic"), external_B=B).run(60, store_every=1)
    assert float(jnp.max(jnp.abs(out.B))) == 0.0
    assert float(jnp.max(jnp.abs(out.E[:, :, 1:]))) == 0.0
    assert float(jnp.max(jnp.abs(out.J[:, :, 1:]))) == 0.0
    vy = np.asarray(out.v[:, 0, 1])
    assert np.allclose(vy, 1e5 * np.cos(omega_c * np.asarray(out.t)), atol=2e3)


def test_the_two_field_models_agree_between_walls_and_differ_by_the_mean_field_in_a_ring():
    """A Langmuir oscillation along the grid has no transverse field, so the two models
    solve the same problem. Between walls they agree to round-off, and not merely to the
    truncation error of the step: Ampere's law advanced with the continuity current keeps
    the discrete Gauss law exactly, and the wall fixes the same constant of integration
    for both, so the two routes to E_x reach the same field.

    In a periodic box they do not, and the difference is a degree of freedom rather than
    an error: a ring has no wall to fix the constant of integration, so Ampere's law
    carries the mean field the net particle current drives, while the Gauss solve sets the
    mean to zero. Here the quiet start's own noise builds a mean field of a few volts per
    metre over eight plasma periods. Neither is wrong; they are different conventions, and
    a comparison between them has to be of the fluctuating field."""
    electrons = Species.electrons(n=4000, density=DENSITY, vth=(0.3 * SIGMA, 0, 0), sampling="low_noise",
                                  perturbation_amplitude=1e-6, perturbation_mode=1)
    ions = Species.ions(n=1000, density=DENSITY, mass_ratio=1e9, vth=0.0, sampling="low_noise")

    def final_field(model, steps_per_period, **domain):
        out = Simulation(box(cells=32, steps_per_plasma_period=steps_per_period, **domain),
                         [electrons, ions], Solver(model=model)).run(int(8 * steps_per_period))
        assert float(gauss_residual(out)[-1]) < 1e-12
        return np.asarray(out.E[-1, :, 0])

    for steps_per_period in (10.0, 40.0):
        walled = [final_field(model, steps_per_period, particle_bc="reflective", field_bc="reflective")
                  for model in ("electromagnetic", "electrostatic")]
        assert np.allclose(walled[0], walled[1], rtol=0, atol=1e-12 * np.abs(walled[0]).max())

    ring = [final_field(model, 10.0) for model in ("electromagnetic", "electrostatic")]
    assert abs(ring[1].mean()) < 1e-12 * np.abs(ring[1]).max()
    assert abs(ring[0].mean()) > 0.01 * np.abs(ring[0]).max()


def test_the_implicit_scheme_refuses_the_gauss_solve_and_takes_the_electrostatic_model():
    # W11 made the implicit electrostatic model an Ampere update; only the projection is refused
    with pytest.raises(ValueError, match="gauss"):
        Simulation(Domain(), [Species.electrons(n=10, density=1e10)],
                   Solver(algorithm="implicit", field_solver="gauss"))
    Simulation(Domain(), [Species.electrons(n=10, density=1e10)], Solver(algorithm="implicit", model="electrostatic"))


@pytest.mark.parametrize("solver, message", [
    (Solver(algorithm="implicit"), "algorithm='explicit'"),
    (Solver(model="electromagnetic"), "electrostatic"),
])
def test_unsupported_source_combinations_are_refused_rather_than_half_done(solver, message):
    # a reflective field wall, so that the implicit case reaches the source's own objection
    # and not the open plane's, which is tested on its own above
    species = Species("electrons", 100, -1.0, mass_electron, 0.0, source=maxwellian_source(4))
    with pytest.raises(ValueError, match=message):
        Simulation(box(particle_bc="absorbing", field_bc="reflective"), [species], solver)


def test_a_source_needs_walls_and_a_wall_that_takes_particles_back():
    species = Species("electrons", 100, -1.0, mass_electron, 0.0, source=maxwellian_source(4))
    with pytest.raises(ValueError, match="periodic box"):
        Simulation(box(), [species], Solver(model="electrostatic"))
    with pytest.raises(ValueError, match="absorbing"):
        Simulation(box(particle_bc=("reflective", "absorbing"), field_bc=("open", "absorbing")),
                   [species], Solver(model="electrostatic"))


# --- time, restart and the streaming moments ------------------------------------------------------

def test_the_clock_is_absolute_and_a_run_split_in_two_is_the_run_taken_whole():
    """A continued run carries the time, the particles, the fields, the random key, the
    source and the wall ledger, so splitting a run changes nothing but where the output
    is cut."""
    domain = box(cells=32, particle_bc="absorbing", field_bc=("open", "absorbing"))
    species = Species("electrons", 2000, -1.0, mass_electron, 0.0,
                      source=maxwellian_source(8, density=1e-4 * DENSITY))
    sim = Simulation(domain, [species], Solver(model="electrostatic"))
    whole = sim.run(120, store_every=40, moments=True)
    first = sim.run(40, store_every=40, moments=True)
    rest = sim.run(80, store_every=40, moments=True, state=first.state)
    assert float(first.t[-1]) == pytest.approx(40 * domain.dt, rel=1e-12)
    assert np.allclose(np.asarray(rest.t), np.asarray(whole.t[1:]), rtol=1e-12, atol=0)
    # the step count is absolute too, so a cumulative window is a difference of counts and
    # never the length of an array
    assert list(np.asarray(whole.steps)) == [40, 80, 120]
    assert list(np.asarray(first.steps)) == [40] and list(np.asarray(rest.steps)) == [80, 120]
    assert np.allclose(np.asarray(rest.E[-1]), np.asarray(whole.E[-1]), rtol=1e-12, atol=0)
    assert np.allclose(np.asarray(rest.state.w), np.asarray(whole.state.w), rtol=1e-12, atol=0)
    assert np.allclose(np.asarray(rest.wall.injected[-1]), np.asarray(whole.wall.injected[-1]),
                       rtol=1e-12, atol=0)
    assert np.allclose(np.asarray(rest.moments[-1]), np.asarray(whole.moments[-1]), rtol=1e-10, atol=0)


def test_the_ten_moments_give_a_temperature_tensor_without_a_particle_history():
    """A pressure or a temperature *tensor* needs the six independent second moments, and having
    them deposited is what makes both available from a run that stored no phase space at all.
    A quiet anisotropic Maxwellian has a known one: T_ii = m sigma_i^2 with sigma = vth/sqrt(2),
    and nothing off the diagonal.

    How many rows to keep is a choice, because the second moments are not free -- 58 % of a step
    against the first four's 20 %, measured -- so `run(moments=...)` takes the level."""
    from jaxincell import moment_profiles

    sigma = np.sqrt(2.0 * e_charge / mass_electron)                  # 2 eV along x
    vth = (np.sqrt(2) * sigma, sigma, 0.0)                           # 2 eV, 1 eV, cold
    domain = Domain(length=1e-2, cells=16, dt_over_dx_c=1.0)
    electrons = Species.electrons(n=40000, density=DENSITY, vth=vth, sampling="low_noise")
    ions = Species.ions(n=4000, density=DENSITY, mass_ratio=1e9, vth=0.0, sampling="low_noise")
    sim = Simulation(domain, [electrons, ions], Solver(model="electrostatic"))
    out = sim.run(20, store_every=5, moments="full")
    assert out.moments.shape[1:] == (2, len(Simulation.MOMENTS), 16)

    profiles = moment_profiles(out, 0, -1)
    inside = slice(4, -4)
    assert float(jnp.mean(profiles["density"][0][inside])) == pytest.approx(DENSITY, rel=1e-3, abs=0)
    assert np.all(np.abs(np.asarray(profiles["velocity"])[0][:, inside]) < 0.02 * sigma)
    kelvin = np.asarray(profiles["temperature"])[0][:, :, inside].mean(axis=2) / e_charge
    assert np.allclose(np.diag(kelvin), [2.0, 1.0, 0.0], rtol=2e-3, atol=1e-3)
    assert np.abs(kelvin - np.diag(np.diag(kelvin))).max() < 1e-3    # and nothing off the diagonal
    assert np.allclose(kelvin, kelvin.T, rtol=0, atol=0)             # symmetric by construction
    pressure = np.asarray(profiles["pressure"])[0][:, :, inside].mean(axis=2)
    assert np.allclose(pressure, kelvin * e_charge * DENSITY, rtol=2e-3, atol=0)

    # the cheaper levels give what they say and no more, and a level that does not exist is refused
    assert sorted(moment_profiles(sim.run(20, store_every=5, moments="flux"))) == ["density", "velocity"]
    assert sorted(moment_profiles(sim.run(20, store_every=5, moments="density"))) == ["density"]
    assert sim.run(4, store_every=4, moments=False).moments is None
    with pytest.raises(ValueError, match="moments is False"):
        sim.run(4, moments="pressure")
    with pytest.raises(ValueError, match="kept no moments"):
        moment_profiles(sim.run(4, store_every=4))
    with pytest.raises(ValueError, match="span at least one step"):
        moment_profiles(out, 0, 0)


def test_a_window_of_the_running_sums_is_a_difference_over_a_difference():
    """A running sum is taken *after* the chunk it ends, so the sums at stored steps a and b are
    `steps[b] - steps[a]` apart and not one chunk more. Dividing by one more read a constant
    density back at 29/30 of itself, a 3.3 % bias in every density comparison of the sheath
    examples and of the documentation figure, in the direction that makes a run look too thin.

    A population that does not move gives the same profile at every step, so every window of it
    -- the first interval, the last, one in the middle, one spanning a restart -- has to return
    that profile exactly, whatever the stride."""
    domain = box(cells=16, particle_bc="absorbing", field_bc="reflective")
    # uncharged, so it feels no field and deposits none: its profile is the same at every step
    frozen = Species("frozen", 400, 0.0, 1e-10, 1e-12, sampling="low_noise")
    sim = Simulation(domain, [frozen], Solver(model="electrostatic"))
    out = sim.run(60, store_every=10, moments=True, store_particles=False)
    profile = np.asarray(out.moments[0]) / float(out.steps[0])          # the first interval
    assert np.all(profile[0, 0] > 0)
    assert list(np.asarray(out.steps)) == [10, 20, 30, 40, 50, 60]
    for a, b in ((0, 5), (2, 5), (4, 5), (0, 1), (1, 4)):
        window = np.asarray(out.moments[b] - out.moments[a]) / float(out.steps[b] - out.steps[a])
        assert np.allclose(window, profile, rtol=1e-12, atol=0)
    # the off-by-one, stated so that it cannot come back unnoticed
    stored, late = len(out.t), 3
    wrong = np.asarray(out.moments[-1] - out.moments[late]) / ((stored - late) * 60 // stored)
    assert np.allclose(wrong, profile * (stored - 1 - late) / (stored - late), rtol=1e-12, atol=0)
    # and a window that spans a restart is the same window
    first = sim.run(30, store_every=10, moments=True, store_particles=False)
    rest = sim.run(30, store_every=10, moments=True, store_particles=False, state=first.state)
    assert list(np.asarray(rest.steps)) == [40, 50, 60]
    across = np.asarray(rest.moments[-1] - first.moments[0]) / float(rest.steps[-1] - first.steps[0])
    assert np.allclose(across, profile, rtol=1e-12, atol=0)


def test_the_streaming_moments_are_the_deposit_and_need_no_particle_history():
    """The running sums are the same profiles a deposit of the stored particles gives, and
    they are there when the particles are not, which is what makes a mean over every step
    of a long window affordable."""
    domain = box(cells=32, particle_bc=("thermal", "absorbing"), field_bc=("reflective", "absorbing"))
    electrons = Species.electrons(n=2000, density=DENSITY, vth=(np.sqrt(2) * SIGMA, 0, 0), sampling="low_noise")
    ions = Species.ions(n=2000, density=DENSITY, mass_ratio=400.0, electrons=electrons, sampling="low_noise")
    sim = Simulation(domain, [electrons, ions], Solver(model="electrostatic"))
    stored = sim.run(2, store_every=1, moments=True)
    direct = sim.moments(stored.x[0], stored.v[0], stored.weight[0])
    assert np.allclose(np.asarray(stored.moments[0]), np.asarray(direct), rtol=1e-10)
    light = sim.run(2, store_every=1, store_particles=False, moments=True)
    assert light.x is None and np.allclose(np.asarray(light.moments[-1]), np.asarray(stored.moments[-1]))
    assert sim.run(2).moments is None


# --- the sheath edge and the analytic reference ------------------------------------------------------

def test_the_sheath_edge_is_interpolated_and_says_when_there_is_none():
    position = jnp.linspace(0.0, 10.0, 11)
    edge, count = bohm_edge(position, position, 5.5)
    assert float(edge) == pytest.approx(5.5) and int(count) == 1
    edge, count = bohm_edge(position, 0.2 * position, 5.0)
    assert np.isnan(float(edge)) and int(count) == 0
    flow = jnp.array([0.0, 1.0, 6.0, 1.0, 0.0, 1.0, 2.0, 3.0, 7.0, 8.0, 9.0])
    edge, count = bohm_edge(position, flow, 5.0)
    assert int(count) == 2 and float(edge) == pytest.approx(1.8)
    assert np.isnan(float(bohm_edge(position, jnp.zeros(11), 1.0)[0]))


def test_the_kinetic_reference_solves_its_own_equations():
    """The wall potential is the root of exp(phi)/[1 + erf(sqrt(-phi))] = sqrt(pi/2) v_0,
    the source amplitude makes the source plane neutral, and the densities are the ones
    energy conservation gives: n_e = n_i = 1 where phi = 0, and only the outgoing
    electrons are left at the wall."""
    for beam_speed in (0.1, 0.2, 0.3):
        phi = float(floating_potential(beam_speed))
        assert np.exp(phi) / (1 + float(jax.scipy.special.erf(np.sqrt(-phi)))) == pytest.approx(
            np.sqrt(np.pi / 2) * beam_speed, rel=1e-12)
        n_e, n_i = densities(np.array([0.0, phi]), phi, beam_speed, 1836.0)
        assert n_e[0] == pytest.approx(1.0, rel=1e-12) and n_i[0] == pytest.approx(1.0, rel=1e-12)
        assert n_e[1] == pytest.approx(0.5 * float(source_density(phi)) * np.exp(phi), rel=1e-12)
    assert float(floating_potential(0.2)) == pytest.approx(-0.7992615777938566, abs=1e-14)
    assert float(source_density(floating_potential(0.2))) == pytest.approx(1.114897194662092, rel=1e-14)
    # the left side is 1 at phi = 0, not 1/2, so a root exists up to v_0 = sqrt(2/pi) = 0.7979.
    # The bound had been half of that, and it refused beam speeds whose roots are perfectly good
    for beam_speed, root in ((0.5, -0.13411679069319798), (0.7, -0.012507021188775884)):
        phi = float(floating_potential(beam_speed))
        assert phi == pytest.approx(root, abs=1e-14)
        assert np.exp(phi) / (1 + float(jax.scipy.special.erf(np.sqrt(-phi)))) == pytest.approx(
            np.sqrt(np.pi / 2) * beam_speed, rel=1e-7)
    with pytest.raises(ValueError, match="sqrt\\(2/pi\\)"):
        floating_potential(0.9)
    # the relation has a domain, and asking outside it says so instead of clipping
    with pytest.raises(ValueError, match="the kinetic relation holds"):
        densities(-1.0, -0.8, 0.2, 1836.0)
    with pytest.raises(ValueError, match="the kinetic relation holds"):
        densities(40.0, -0.8, 0.2, 1836.0)
    # a positive potential is inside it: the presheath of a maintained sheath sits above the
    # source plane, and clipping it to zero was worth per cent in the density comparison
    warm, _ = densities(0.05, -0.8, 0.2, 1836.0)
    assert warm == pytest.approx(0.5 * float(source_density(-0.8)) * np.exp(0.05)
                                 * (1 + float(jax.scipy.special.erf(np.sqrt(0.85)))), rel=1e-12)
    # the amplitude and the cutoff are separate: one is what the run was configured with, the
    # other what it reached
    assert densities(0.0, -0.8, 0.2, 1836.0, amplitude=2.0)[0] == pytest.approx(
        2.0 / float(source_density(-0.8)) * densities(0.0, -0.8, 0.2, 1836.0)[0], rel=1e-12)
    assert float(hobbs_wesson(1836.0)) == pytest.approx(0.5 * np.log(1836.0 / (2 * np.pi)), rel=1e-12)
    assert float(hobbs_wesson(400.0, 0.5)) == pytest.approx(float(hobbs_wesson(400.0)) - np.log(2), rel=1e-12)


def test_a_maintained_sheath_reaches_the_kinetic_floating_potential():
    """The whole model end to end: a reservoir of electrons at rest and a cold ion beam at
    Mach 8.6 enter through an open plane, a floating conductor collects what reaches it,
    and the potential it settles at is the one equal particle currents demand. The plasma
    is quasineutral away from the wall and the electrons are pushed out of the sheath while
    the beam is not, which is the positive charge that holds the drop up."""
    beam_speed, mass_ratio, cells, capacity, emit, steps = 0.2, 1836.0, 50, 12000, 12, 2400
    phi_wall = float(floating_potential(beam_speed))
    domain = box(cells=cells, particle_bc="absorbing", field_bc=("open", "absorbing"))
    electrons = Species("electrons", capacity, -1.0, mass_electron, DENSITY, (np.sqrt(2) * SIGMA, 0, 0),
                        active=capacity // 4, sampling="low_noise",
                        source=maxwellian_source(emit, density=float(source_density(phi_wall)) * DENSITY))
    ions = Species("ions", capacity, 1.0, mass_ratio * mass_electron, DENSITY, 0.0, (beam_speed * SIGMA, 0, 0),
                   active=capacity // 4, sampling="low_noise",
                   source=Source(density=DENSITY, vth=0.0, drift=(beam_speed * SIGMA, 0, 0), emit=emit))
    out = Simulation(domain, [electrons, ions], Solver(model="electrostatic")).run(
        steps, seed=0, store_every=steps // 60, store_particles=False, moments=True)
    late = slice(30, None)
    measured = float(jnp.mean(potential(out)[late, -1]))
    assert measured == pytest.approx(phi_wall, abs=0.08)
    assert float(out.wall.overflow[-1]) == 0.0
    window = np.asarray(out.moments[-1] - out.moments[30]) / float(out.steps[-1] - out.steps[30])
    n_e, n_i = window[0, 0] / DENSITY, window[1, 0] / DENSITY
    assert np.allclose(n_e[cells // 4:cells // 2], 1.0, atol=0.06)
    assert np.allclose(n_i[cells // 4:cells // 2], 1.0, atol=0.06)
    assert n_e[-2] < 0.75 * n_i[-2]                   # the sheath is a layer of positive charge
    # the collector draws no net current once it floats
    late_charge = np.asarray(out.wall.collected)[-1, :, 1] - np.asarray(out.wall.collected)[30, :, 1]
    assert late_charge[0] == pytest.approx(late_charge[1], rel=0.05)


def test_only_some_species_need_a_source():
    """A species without one keeps the population it started with while the source
    maintains the other: electrons supplied through the plane against a fixed neutralising
    background of heavy ions."""
    domain = box(cells=32, particle_bc="absorbing", field_bc=("open", "absorbing"))
    electrons = Species("electrons", 4000, -1.0, mass_electron, 0.0,
                        source=maxwellian_source(10, density=1e-4 * DENSITY))
    ions = Species.ions(n=500, density=1e-4 * DENSITY, mass_ratio=1e9, vth=0.0, sampling="low_noise")
    out = Simulation(domain, [electrons, ions], Solver(model="electrostatic")).run(300, store_particles=False)
    injected = np.asarray(out.wall.injected)[-1]
    assert injected[0].sum() > 0 and injected[1].sum() == 0.0
    assert float(jnp.sum(out.state.w[4000:])) == pytest.approx(1e-4 * DENSITY * domain.length, rel=1e-12)


def test_an_ensemble_of_reservoirs_is_one_vmap_and_one_compilation():
    """Every physical number in a Source is a pytree leaf, so a scan over reservoir
    densities is a vmap of the run rather than a loop of them, and the `None` template a
    tree operation builds to say which axes to map is not mistaken for a configuration."""
    domain = box(cells=16, particle_bc="absorbing", field_bc=("open", "absorbing"))

    def emitted(density):
        source = maxwellian_source(6, density=density)
        species = Species("electrons", 300, -1.0, mass_electron, 0.0, source=source)
        return Simulation(domain, [species], Solver(model="electrostatic")).run(
            20, store_particles=False).wall.injected[-1, 0, 0]

    densities = jnp.array([1e-6, 2e-6, 4e-6]) * DENSITY
    together = jax.vmap(emitted)(densities)
    assert np.allclose(np.asarray(together), [float(emitted(d)) for d in densities], rtol=1e-12)
    assert np.allclose(np.asarray(together) / np.asarray(together)[0], [1.0, 2.0, 4.0], rtol=1e-12)

    # the same ensemble through a Source built once, mapped over its density alone
    axes = jax.tree.map(lambda _: None, maxwellian_source(6)).replace(density=0)
    assert axes.emit == 6 and axes.vth == (None, None, None) and axes.density == 0
    stacked = maxwellian_source(6).replace(density=densities)

    def from_source(source):
        species = Species("electrons", 300, -1.0, mass_electron, 0.0, source=source)
        return Simulation(domain, [species], Solver(model="electrostatic")).run(
            20, store_particles=False).wall.injected[-1, 0, 0]

    assert np.allclose(np.asarray(jax.vmap(from_source, in_axes=(axes,))(stacked)),
                       np.asarray(together), rtol=1e-12)


def test_a_reservoir_given_as_samples_crosses_the_plane_like_the_closed_form_it_was_drawn_from():
    """`model="sampled"` is the reservoir handed over as velocities instead of as a formula,
    for a distribution that is none of the three closed forms -- one another code computed,
    or one that was measured. What it has to get right is the same thing the closed forms
    do: the flux is `n <v_n>_+` over the distribution **behind** the plane, and what crosses
    is drawn in proportion to the inward normal component, not uniformly.

    Checked against the Maxwellian it is given, where both are known: the flux, the mean
    and mean square of the crossing normal speed (`sqrt(pi/2)` and `2` in units of sigma),
    and the tangential components, which the plane does not select on.
    """
    rng = np.random.default_rng(0)
    velocities = SIGMA * rng.standard_normal((200000, 3))
    sampled = Source(density=DENSITY, samples=velocities, emit=4)
    closed = maxwellian_source(4)
    assert sampled.model == "sampled"                     # inferred from the samples alone
    # the Monte Carlo error of <v_n>_+ over 200000 samples is a few parts in a thousand
    assert float(crossing_flux(sampled)) == pytest.approx(float(crossing_flux(closed)), rel=0.02)

    drawn = np.asarray(sample_crossing(random.PRNGKey(0), sampled, 200000, 1.0))
    assert drawn[:, 0].mean() / SIGMA == pytest.approx(np.sqrt(np.pi / 2), rel=0.02)
    assert (drawn[:, 0] ** 2).mean() / SIGMA ** 2 == pytest.approx(2.0, rel=0.03)
    assert abs(drawn[:, 1].mean()) < 0.02 * SIGMA and (drawn[:, 1] ** 2).mean() == pytest.approx(
        SIGMA ** 2, rel=0.03)
    assert (drawn[:, 0] > 0).all()                        # nothing that was going the other way

    # the same samples at the right wall: the flux is the same by symmetry and every
    # particle enters travelling the other way
    right = Source(density=DENSITY, samples=velocities, emit=4, side="right")
    assert float(crossing_flux(right)) == pytest.approx(float(crossing_flux(sampled)), rel=0.02)
    assert (np.asarray(sample_crossing(random.PRNGKey(0), right, 1000, -1.0))[:, 0] < 0).all()


def test_samples_carry_the_correlations_that_three_one_dimensional_draws_cannot():
    """The reason for the model. The entrance condition of a magnetised presheath is
    `F ~ v_par^2 exp(-v_par^2/2 - v_perp^2/2)` along a field at a grazing angle to the wall
    (Geraldini, Parra and Militello 2019): the `v_par^2` is the kinetic Chodura condition,
    which empties the distribution at zero parallel velocity, and the field angle mixes the
    parallel and perpendicular directions into every Cartesian component. Neither survives
    being written as a normal distribution times two tangential ones.

    The parallel speed is drawn as the speed of a three-dimensional normal vector, whose
    density is exactly `v^2 exp(-v^2/2)`. Under a tenth of a per cent of it lies below
    `0.1`, where a Maxwellian puts eight per cent, and the two Cartesian components the
    field tilts are anticorrelated, because this distribution is narrower along the field
    than across it.
    """
    rng = np.random.default_rng(1)
    angle = np.radians(4.0)
    direction = np.array([np.sin(angle), 0.0, np.cos(angle)])
    across = np.array([np.cos(angle), 0.0, -np.sin(angle)])
    parallel = np.sqrt(rng.chisquare(3, 200000))              # density v^2 exp(-v^2/2)
    perpendicular = rng.standard_normal((parallel.size, 2))
    velocities = SIGMA * (parallel[:, None] * direction + perpendicular[:, 0:1] * across
                          + perpendicular[:, 1:2] * np.array([0.0, 1.0, 0.0]))
    source = Source(density=DENSITY, samples=velocities, emit=4)
    drawn = np.asarray(sample_crossing(random.PRNGKey(0), source, 200000, 1.0))

    along = drawn @ direction / SIGMA
    assert (along < 0.1).mean() < 1e-3                        # the Chodura hole survives the draw
    assert (np.abs(perpendicular[:, 0]) < 0.1).mean() > 0.07  # where a Maxwellian has its peak
    # what the draw has to reproduce is the reservoir weighted by its own inward normal
    # component, so the reference is that weighted distribution and not an unweighted moment
    weight = np.maximum(velocities[:, 0], 0.0)

    def weighted(a, b):
        mean_a, mean_b = np.average(a, weights=weight), np.average(b, weights=weight)
        cov = np.average((a - mean_a) * (b - mean_b), weights=weight)
        return cov / np.sqrt(np.average((a - mean_a) ** 2, weights=weight)
                             * np.average((b - mean_b) ** 2, weights=weight))

    correlation = np.corrcoef(drawn[:, 0], drawn[:, 2])[0, 1]
    assert correlation < -0.02                                # narrower along the field than across
    assert correlation == pytest.approx(weighted(velocities[:, 0], velocities[:, 2]), abs=0.01)
    assert drawn[:, 0].mean() == pytest.approx(np.average(velocities[:, 0], weights=weight), rel=0.01)
    # and the flux is the reservoir's own, not what a Maxwellian of the same spread sends
    assert float(crossing_flux(source)) == pytest.approx(
        DENSITY * np.maximum(velocities[:, 0], 0).mean(), rel=1e-12)


def test_a_sampled_reservoir_is_refused_when_it_is_not_one():
    """`samples` and `model="sampled"` are the same statement, so one without the other is
    a mistake, and the shape is the reservoir's velocities and nothing else."""
    rng = np.random.default_rng(2)
    with pytest.raises(ValueError, match="shape"):
        Source(density=DENSITY, samples=rng.standard_normal((10, 2)), emit=4)
    with pytest.raises(ValueError, match="shape"):
        Source(density=DENSITY, samples=rng.standard_normal(10), emit=4)
    with pytest.raises(ValueError, match="needs them"):
        Source(density=DENSITY, vth=(SIGMA,) * 3, model="sampled", emit=4)
    with pytest.raises(ValueError, match="needs them"):
        Source(density=DENSITY, samples=rng.standard_normal((10, 3)), model="maxwellian", emit=4)


# --- a source that emits every k steps -----------------------------------------------------

def _inject_as_it_was(key, source, block, x, v, w, qm, charge_over_mass, dt, length, field, push):
    """:func:`jaxincell._sources.inject` as it stood before ``Source.every`` existed
    (7a6cfb4), operation for operation: the reference ``every=1`` has to reproduce."""
    start, n = block
    emit = source.emit
    inward = 1.0 if source.side == "left" else -1.0
    weight = crossing_flux(source) * dt / emit
    velocity = sample_crossing(key, source, emit, inward)
    fraction = (jnp.arange(emit) + 0.5) / emit
    flight = (1.0 - fraction) * dt
    wall = -inward * length / 2
    at_plane = jnp.broadcast_to(field, (emit, 6))
    acceleration = charge_over_mass * (at_plane[:, :3] + jnp.cross(velocity, at_plane[:, 3:]))
    entry = wall + velocity[:, 0] * flight + 0.5 * acceleration[:, 0] * flight ** 2
    carried = push(velocity, at_plane, jnp.full((emit,), charge_over_mass), ((0.5 - fraction) * dt)[:, None])
    position = jnp.stack([entry, jnp.zeros(emit), jnp.zeros(emit)], axis=1)
    slots = start + jax.lax.top_k(-jax.lax.dynamic_slice(w, (start,), (n,)), emit)[1]
    overflow = jnp.max(w[slots])
    return (x.at[slots].set(position), v.at[slots].set(carried), w.at[slots].set(weight),
            qm.at[slots].set(charge_over_mass), weight, velocity, overflow)


def _inject_step_as_it_was(self, key, x, u, w, qm, wall, E, B, rho, step):
    """``Simulation._inject`` as it stood before ``Source.every`` existed; ``step`` is new and unused."""
    d = self.domain

    def push(velocity, fields, charge_over_mass, interval):
        return self._velocity(self._accelerate(self._momentum(velocity), fields, charge_over_mass, interval))
    injected, energy, momentum = wall.injected, wall.energy_injected, wall.momentum_injected
    overflow = wall.overflow
    for i, (sp, block) in enumerate(zip(self.species, self.blocks)):
        key, k = random.split(key)
        plane = jnp.full((1, 3), (-1.0 if sp.source.side == "left" else 1.0) * d.length / 2)
        x, v, w, qm, weight, entering, spill = _inject_as_it_was(k, sp.source, block, x, self._velocity(u), w, qm,
                                                                 sp.charge_si / sp.mass, d.dt, d.length,
                                                                 self._fields_at(plane, E, B, rho)[0], push)
        u = self._momentum(v)
        side = 0 if sp.source.side == "left" else 1
        carried = self._momentum(entering)
        injected = injected.at[i, side].add(weight * sp.source.emit)
        energy = energy.at[i, side].add(weight * jnp.sum(self._kinetic(sp.mass, carried)))
        momentum = momentum.at[i, side].add(weight * sp.mass * jnp.sum(carried, axis=0))
        overflow = jnp.maximum(overflow, spill)
    return x, u, w, qm, wall.replace(injected=injected, energy_injected=energy,
                                     momentum_injected=momentum, overflow=overflow)


def test_a_source_that_emits_every_step_is_the_source_it_was(monkeypatch):
    """``every=1``, the default, is the code before ``every`` existed, bit for bit: two species,
    a Maxwellian and a cold beam, entering a floating sheath in a magnetic field, where the
    entry's partial push and the collector closure both act. A reordered expression -- the
    weight as ``Gamma (dt / N) k`` rather than ``Gamma dt k / N`` -- is the same number to a
    rounding error and fails this."""
    domain = box(cells=24, particle_bc="absorbing", field_bc=("open", "absorbing"))
    electrons = Species("electrons", 3000, -1.0, mass_electron, DENSITY, (np.sqrt(2) * SIGMA,) * 3,
                        active=800, sampling="low_noise", source=maxwellian_source(6, density=1.1149 * DENSITY))
    ions = Species("ions", 3000, 1.0, 1836 * mass_electron, DENSITY, 0.0, (0.2 * SIGMA, 0, 0),
                   active=800, sampling="low_noise",
                   source=Source(density=DENSITY, vth=0.0, drift=(0.2 * SIGMA, 0, 0), emit=6))
    external_B = jnp.zeros((24, 3)).at[:, 2].set(0.1 * OMEGA_PE * mass_electron / e_charge)

    def leaves():
        out = Simulation(domain, [electrons, ions], Solver(model="electrostatic"), external_B=external_B).run(
            60, store_every=20, store_particles=False)
        return [np.asarray(a) for a in jax.tree.leaves((out.state, out.E, out.J, out.rho, out.wall))]

    now = leaves()
    # the run is compiled once per configuration, and the configuration has not changed
    jax.clear_caches()
    monkeypatch.setattr(Simulation, "_inject", _inject_step_as_it_was)
    before = leaves()
    jax.clear_caches()
    assert len(now) == len(before) > 10
    assert all(np.array_equal(a, b) for a, b in zip(now, before))


def test_every_is_a_whole_number_of_steps():
    """``every`` sets a schedule and is a static integer, at least one."""
    assert maxwellian_source(4).every == 1
    assert maxwellian_source(4, every=np.int64(3)).every == 3
    for bad in (0, -2, 2.5, True, "3"):
        with pytest.raises(ValueError, match="whole number of steps"):
            maxwellian_source(4, every=bad)


def test_a_window_of_k_steps_is_emitted_at_once_and_spread_along_its_orbits():
    """With ``every = k`` the particles of one emission stand for ``k`` steps of flux: each
    carries :math:`\\Gamma k\\Delta t/N_{\\rm emit}`, and the one that crossed the plane at the
    fraction :math:`s_j` of the window stands where its orbit has taken it since, not on the
    plane. In a uniform field the orbit is a closed form: :math:`x = x_w + v_0\\tau + a\\tau^2/2`
    at :math:`\\tau = (1 - s_j)k\\Delta t`, with the velocity taken back to :math:`t^n`,
    :math:`v_0 + a(\\tau - \\Delta t/2)`. Piling the window onto the plane would put all of them
    at :math:`x_w`, and a stream of sheets ``k`` steps apart is not a quiet one."""
    k, emit, slots, dt, length, v0, E0 = 5, 8, 32, 1e-9, 1e-2, 1e5, 2e3
    over_mass = e_charge / (1e4 * mass_electron)
    source = Source(density=DENSITY, vth=0.0, drift=(v0, 0, 0), emit=emit, every=k)

    def push(v, fields, qm, interval):
        return boris(v, fields[:, :3], fields[:, 3:], qm[:, None], interval)

    empty = jnp.zeros((slots, 3))
    x, v, w, qm, weight, entering, overflow = inject(
        random.PRNGKey(0), source, (0, slots), empty, empty, jnp.zeros(slots), jnp.zeros(slots), over_mass, dt,
        length, jnp.array([E0, 0.0, 0.0, 0.0, 0.0, 0.0]), push)
    fresh = np.asarray(w) > 0
    assert fresh.sum() == emit and float(overflow) == 0.0
    assert float(weight) == pytest.approx(DENSITY * v0 * k * dt / emit, rel=1e-14, abs=0)
    assert np.all(np.asarray(entering)[:, 0] == v0)            # what the reservoir sent, not the back-dated
    tau = (1 - (np.arange(emit) + 0.5) / emit) * k * dt
    a = over_mass * E0
    # the arrays hold them in slot order; the orbit is monotonic in tau, so sort both
    assert np.sort(np.asarray(x)[fresh, 0]) == pytest.approx(np.sort(-length / 2 + v0 * tau + 0.5 * a * tau ** 2),
                                                             rel=1e-13, abs=0)
    assert np.sort(np.asarray(v)[fresh, 0]) == pytest.approx(np.sort(v0 + a * (tau - dt / 2)), rel=1e-13, abs=0)
    assert np.all(np.asarray(qm)[fresh] == over_mass)


def test_emitting_every_k_steps_puts_in_the_prescribed_flux_window_by_window():
    """A source with ``every = k`` emits on the last step of each window of ``k`` and on no
    other: the ledger moves by exactly :math:`\\Gamma k\\Delta t` there and not at all
    between, so any ``k`` consecutive steps hold one window, and after a whole number of
    windows the emitted weight is the one ``every = 1`` emits, :math:`\\Gamma t`. Every live
    particle carries :math:`\\Gamma k\\Delta t/N_{\\rm emit}`."""
    domain = box(particle_bc="absorbing", field_bc=("open", "absorbing"))
    k, steps, emit, tenuous = 5, 40, 7, 1e-6 * DENSITY
    flux = tenuous * SIGMA / np.sqrt(2 * np.pi)
    species = Species("electrons", 400, -1.0, mass_electron, 0.0,
                      source=Source(density=tenuous, vth=(np.sqrt(2) * SIGMA, 0, 0), emit=emit, every=k))
    out = Simulation(domain, [species], Solver(model="electrostatic")).run(
        steps, store_every=1, store_particles=False)
    ledger = np.asarray(out.wall.injected)[:, 0, 0]
    added = np.diff(np.concatenate([[0.0], ledger]))
    emitting = np.asarray(out.steps) % k == 0                  # steps k-1, 2k-1, ...: stored after them
    assert emitting.sum() == steps // k
    assert np.all(added[~emitting] == 0.0)
    assert added[emitting] == pytest.approx(flux * k * domain.dt, rel=1e-12, abs=0)
    assert np.convolve(added, np.ones(k), "valid") == pytest.approx(flux * k * domain.dt, rel=1e-12, abs=0)
    assert ledger[-1] / (steps * domain.dt) == pytest.approx(flux, rel=1e-12, abs=0)
    w = np.asarray(out.state.w)
    assert w[w > 0] == pytest.approx(flux * k * domain.dt / emit, rel=1e-12, abs=0)


@functools.lru_cache(maxsize=None)
def _free_stream(every, seeds):
    """Density profile over a late window, and live particle count, of a tenuous drifting
    reservoir streaming across an empty box, one run per seed: see the two tests below."""
    cells, steps, emit, tenuous = 10, 3200, 10, 1e-10 * DENSITY
    # v k dt = 0.25 dx at the mean crossing speed 3.3 sigma and k = 20, and a residence of 800 steps
    domain = box(cells=cells, steps_per_plasma_period=264.0, particle_bc="absorbing", field_bc="reflective")
    source = Source(density=tenuous, vth=(np.sqrt(2) * SIGMA,) * 3, drift=(3 * SIGMA, 0, 0), emit=emit,
                    every=every)
    species = Species("electrons", 12000 // every if every > 1 else 12000, -1.0, mass_electron, 0.0,
                      source=source)

    def run(seed):
        out = Simulation(domain, [species], Solver(model="electrostatic")).run(
            steps, seed=seed, store_every=steps // 4, store_particles=False, moments=True)
        # the window from half-way to the end, in units of the reservoir density
        return ((out.moments[-1] - out.moments[1])[0, 0] / (steps // 2) / tenuous,
                jnp.sum(out.state.w > 0), out.overflow[-1])

    profiles, live, overflow = jax.vmap(run)(jnp.asarray(seeds))
    assert np.all(np.asarray(overflow) == 0.0)
    return np.asarray(profiles), np.asarray(live)


@pytest.mark.xdist_group("free_stream")      # one worker computes the shared runs once
def test_emitting_every_k_steps_leaves_the_streaming_density_where_it_was():
    """A drifting reservoir (u = 3 sigma, so no slow tail to wait for) streams freely across
    an empty box, and the late-time density with ``every = 20`` is the one ``every = 1``
    gives, cell by cell, within the noise measured from eight seeds of the first: the
    standard error of their mean, four of them allowed. The reference emits twenty times the
    draws and is not counted in that error, which only makes the test stricter.

    The one exception is the plane's own cell, and it is expected: a particle is in the box
    only from the emission after it crossed, so within :math:`v k\\Delta t` of the plane --
    0.25 of a cell here, at the mean crossing speed -- the density is short by a ramp. It
    takes 7 % from the first cell and nothing measurable from the rest."""
    reference, _ = _free_stream(1, (0,))
    windows, _ = _free_stream(20, tuple(range(8)))
    reference, mean = reference[0], windows.mean(axis=0)
    error = windows.std(axis=0, ddof=1) / np.sqrt(len(windows))
    assert np.all(error[1:] < 0.02) and np.all(error > 0)     # the noise is measured, and it is small
    assert np.all(np.abs(mean[1:] - reference[1:]) < 4 * error[1:])
    assert np.mean(reference[1:-1]) == pytest.approx(0.9987, abs=0.02)   # n Phi(3), the half-space in front
    assert 0.03 < (reference[0] - mean[0]) / reference[0] < 0.12        # the ramp, and only there


@pytest.mark.xdist_group("free_stream")      # one worker computes the shared runs once
def test_emitting_every_k_steps_divides_the_pool_by_k():
    """The pool a species needs is what is alive at once, ``emit / every`` times the residence
    in steps: the same stream at ``every = 20`` holds a twentieth of the particles, which is
    what makes a residence of a million steps affordable."""
    _, live_every_step = _free_stream(1, (0,))
    _, live_every_twenty = _free_stream(20, tuple(range(8)))
    assert live_every_step[0] > 5000
    assert live_every_step[0] / live_every_twenty.mean() == pytest.approx(20, rel=0.05, abs=0)


def test_the_charge_closes_with_a_source_that_emits_every_k_steps():
    """The discrete Gauss law, the independent charge balance and the floating collector's
    current closure hold to round-off with ``every > 1`` as with one: on an idle step the
    source adds nothing to the arrays and nothing to the ledger, and on an emitting one it adds
    the same thing to both."""
    domain = box(cells=32, particle_bc="absorbing", field_bc=("open", "absorbing"))
    electrons = Species("electrons", 4000, -1.0, mass_electron, DENSITY, (np.sqrt(2) * SIGMA,) * 3,
                        active=1000, sampling="low_noise",
                        source=maxwellian_source(12, density=1.1149 * DENSITY, every=2))
    ions = Species("ions", 4000, 1.0, 1836 * mass_electron, DENSITY, 0.0, (0.2 * SIGMA, 0, 0),
                   active=1000, sampling="low_noise",
                   source=Source(density=DENSITY, vth=0.0, drift=(0.2 * SIGMA, 0, 0), emit=15, every=5))
    out = Simulation(domain, [electrons, ions], Solver(model="electrostatic")).run(
        120, store_every=1, store_particles=False)
    assert out.problems == ()
    assert float(out.wall.injected[-1, 1, 0]) > 0 and float(out.wall.arrived[-1, 0, 1]) > 0
    assert np.asarray(charge_balance(out)).max() < 1e-12
    assert np.asarray(gauss_residual(out)).max() < 1e-12
    J, E = np.asarray(out.J)[:, :, 0], np.asarray(out.E)[:, :, 0]
    residual = J[1:] + epsilon_0 * (E[1:] - E[:-1]) / float(domain.dt)
    assert np.abs(residual).max() < 1e-12 * np.abs(J[1:]).max()


def test_a_particle_emitted_past_the_far_wall_is_collected_on_the_step_it_was_emitted():
    """A window long enough for a particle to cross the whole box places it beyond the far
    wall. It is left there on purpose: the collector holds its whole cloud as surface charge,
    and the wall law of the same step takes it, so the ledger records the impact -- at the
    speed it arrived with -- on the step the source emitted it, and the charge closes.

    A beam crossing 0.3 of the box a step, emitted ten at a time every ten steps, stands at
    depths :math:`(1 - s_j)\\,3L`; the seven with :math:`s_j < (3 + 0.15 - 1)/3` reach the wall at the physical
    endpoint, and the other three are still inside. The additional flight is half a
    step, 0.15 L; a future half endpoint would incorrectly count eight."""
    length, cells, v0, k, emit = 1e-2, 16, 1e5, 10, 10
    mass = 1e4 * mass_electron
    domain = Domain(length=length, cells=cells, time_step=0.3 * length / v0, particle_bc="absorbing",
                    field_bc=("open", "absorbing"))
    beam = Species("beam", 200, 1.0, mass, 0.0,
                   source=Source(density=1e6, vth=0.0, drift=(v0, 0, 0), emit=emit, every=k))
    out = Simulation(domain, [beam], Solver(model="electrostatic")).run(k, store_every=1)
    weight = 1e6 * v0 * k * domain.dt / emit
    arrived, injected = np.asarray(out.wall.arrived)[:, 0, 1], np.asarray(out.wall.injected)[:, 0, 0]
    assert np.all(arrived[:-1] == 0) and np.all(injected[:-1] == 0)          # nothing before the window closes
    assert injected[-1] == pytest.approx(emit * weight, rel=1e-12, abs=0)
    assert arrived[-1] == pytest.approx(7 * weight, rel=1e-12, abs=0)
    # at the speed they crossed with, to the beam's own feeble field
    assert float(out.wall.energy_in[-1, 0, 1]) == pytest.approx(7 * weight * 0.5 * mass * v0 ** 2, rel=1e-8, abs=0)
    assert int(np.sum(np.asarray(out.state.w) > 0)) == 3
    assert np.all(np.abs(np.asarray(out.x[-1])[np.asarray(out.weight[-1]) > 0, 0]) < length / 2)
    assert np.asarray(charge_balance(out)).max() < 1e-12


def test_reservoir_quadrature_and_wall_collection_share_the_physical_output_time():
    """The documented midpoint entry window is preserved, but no future wall hit is recorded.

    Entries on the first step are at (s-1/2)dt, including the prescribed startup
    half-window before zero. Their transit time is 2.5: none reaches the collector
    by t=2 and all four have reached it by t=3.
    """
    domain = Domain(length=1., cells=8, time_step=1., particle_bc="absorbing", field_bc="reflective")
    source = Source(density=1., vth=0., drift=(.4, 0., 0.), emit=4)
    species = Species("neutral", 20, 0., 1., 0., source=source)
    out = Simulation(domain, [species], Solver(model="electrostatic", filter_passes=0)).run(3).validate()
    s = (np.arange(4)+.5)/4
    expected = np.sort(np.r_[-.5+.4*(1.5-s), -.5+.4*(2.5-s)])
    live = np.asarray(out.weight[1]) > 0
    np.testing.assert_allclose(np.sort(np.asarray(out.x[1, live, 0])), expected, atol=1e-16)
    np.testing.assert_allclose(out.wall.injected[:, 0, 0], [.4, .8, 1.2], atol=3e-16)
    np.testing.assert_allclose(out.wall.arrived[:, 0, 1], [0., 0., .4], atol=1e-16)
    np.testing.assert_array_equal(np.asarray(out.wall.collected), np.asarray(out.wall.arrived))


def test_a_sheath_fed_every_k_steps_is_differentiable_in_the_reservoir():
    """The weight :math:`\\Gamma k\\Delta t/N_{\\rm emit}` is a smooth function of the reservoir
    density, and an idle step passes the arrays through a ``cond`` rather than dividing by
    anything, so the derivative of a sheath observable -- the wall potential of a floating
    collector -- with respect to the ion reservoir is finite, nonzero, and the slope of the
    observable itself."""
    domain = box(cells=16, particle_bc="absorbing", field_bc=("open", "absorbing"))

    def wall_potential(ion_density):
        electrons = Species("electrons", 1500, -1.0, mass_electron, 0.0,
                            source=maxwellian_source(6, density=1e-2 * DENSITY, every=2))
        ions = Species("ions", 1500, 1.0, 400 * mass_electron, 0.0,
                       source=Source(density=ion_density, vth=0.0, drift=(0.2 * SIGMA, 0, 0), emit=8, every=4))
        out = Simulation(domain, [electrons, ions], Solver(model="electrostatic")).run(40, store_particles=False)
        return potential(out)[-1, -1]

    density = 1e-2 * DENSITY
    slope = float(jax.grad(wall_potential)(density))
    assert np.isfinite(slope) and slope != 0.0
    step = 1e-4 * density
    secant = (float(wall_potential(density + step)) - float(wall_potential(density - step))) / (2 * step)
    assert slope == pytest.approx(secant, rel=1e-4, abs=0)


@pytest.mark.parametrize("boundary", ["periodic", "reflective"])
def test_volume_pulses_have_physical_birth_times_velocities_and_budgets(boundary):
    """Three pulses at t=0,.1,.2 have ages .25,.15,.05 at the final output."""
    domain = Domain(length=1., cells=8, time_step=.05, particle_bc=boundary,
                    field_bc=boundary, length_y=1., length_z=1.)
    velocity = np.array([.1, .2, -.3])
    source = Source(rate=2., drift=velocity, emit=4, every=2)
    species = Species("neutral", 16, 0., 2., 0., drift=(1., 2., 3.), source=source)
    sim = Simulation(domain, [species], Solver(model="electrostatic"))
    initial, _ = sim.initial_state(random.PRNGKey(0))
    np.testing.assert_array_equal(initial.u, np.zeros((16, 3)))
    np.testing.assert_array_equal(initial.qm, np.zeros(16))
    out = sim.run(5).validate()
    live = np.asarray(out.weight[-1]) > 0
    assert live.sum() == 12
    ages = np.repeat([.25, .15, .05], 4)
    sites = np.tile(-.5+(np.arange(4)+.5)/4, 3)
    expected_x = sites + ages*velocity[0]
    np.testing.assert_allclose(np.sort(out.x[-1, live, 0]), np.sort(expected_x), atol=3e-16)
    np.testing.assert_allclose(np.sort(out.x[-1, live, 1]), np.sort(ages*velocity[1]), atol=3e-16)
    np.testing.assert_allclose(np.sort(out.x[-1, live, 2]), np.sort(ages*velocity[2]), atol=3e-16)
    np.testing.assert_allclose(out.v[-1, live], np.tile(velocity, (12, 1)), atol=0)
    np.testing.assert_array_equal(out.v[-1, ~live], np.zeros((4, 3)))
    weight = 2*.05*2/4
    np.testing.assert_allclose(out.weight[-1, live], weight, atol=0)
    total = 12*weight
    expected_budget = np.r_[total, .5*2*total*np.dot(velocity, velocity), 2*total*velocity, 0.]
    np.testing.assert_allclose(out.state.wall.birth_budget[0], expected_budget, atol=2e-16)
    assert out.wall.injected.shape == (5, 1, 2)
    assert float(jnp.sum(out.wall.injected)) == 0.
    prefix = sim.run(3)
    for name in ("x", "v", "weight", "rho", "E"):
        np.testing.assert_array_equal(getattr(prefix, name), getattr(out, name)[:3])


def test_volume_births_preserve_sparse_restart_and_feature_archive(tmp_path):
    from jaxincell import load_state, save_state
    from jaxincell._archive import VOLUME_FORMAT
    domain = Domain(length=1., cells=8, time_step=.05)
    species = Species("neutral", 16, 0., 2., 0., source=Source(rate=2., drift=(.1, .2, -.3), emit=4, every=2))
    sim = Simulation(domain, [species], Solver(model="electrostatic"))
    whole = sim.run(5, snapshot_steps=(1, 4), store_particles=False)
    first = sim.run(3, snapshot_steps=(), store_particles=False)
    path = save_state(tmp_path / "volume", first.state, sim)
    with np.load(path) as data:
        stored = dict(data)
    assert int(stored["format"]) == 6 and int(stored["physics_format"]) == VOLUME_FORMAT
    rest = sim.run(2, snapshot_steps=(1,), state=load_state(path, sim), store_particles=False)
    for a, b in zip(jax.tree.leaves(whole.state), jax.tree.leaves(rest.state)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(rest.wall.birth_budget[-1], whole.wall.birth_budget[-1])
    assert first.wall.birth_budget.shape == (0, 1, 6)
    np.savez(tmp_path / "broken.npz", **{k: v for k, v in stored.items() if k != "wall.birth_budget"})
    with pytest.raises(ValueError, match="format 5"):
        load_state(tmp_path / "broken.npz")
    for budget in (np.zeros(6), np.zeros((2, 6))):
        np.savez(tmp_path / "broken.npz", **{**stored, "wall.birth_budget": budget})
        with pytest.raises(ValueError, match="format 5"):
            load_state(tmp_path / "broken.npz")
    with pytest.raises(ValueError, match="birth_budget"):
        sim.run(1, state=first.state.replace(wall=first.state.wall.replace(birth_budget=None)))


@pytest.mark.parametrize("reflection", [0., .4])
def test_volume_birth_and_wall_loss_budgets_are_independent(reflection):
    domain = Domain(length=1., cells=8, time_step=.4, particle_bc="absorbing", field_bc="reflective",
                    restitution=.5)
    species = Species("neutral", 8, 0., 1., 0., reflection=reflection,
                      source=Source(rate=1., drift=(1., 0., 0.), emit=4, every=2, min_weight=0.))
    out = Simulation(domain, [species], Solver(model="electrostatic")).run(1).validate()
    assert float(out.state.wall.birth_budget[0, 0]) == pytest.approx(.8, rel=1e-14)
    assert float(out.state.wall.birth_budget[0, 1]) == pytest.approx(.4, rel=1e-14)
    assert float(out.state.wall.birth_budget[0, 2]) == pytest.approx(.8, rel=1e-14)
    assert float(out.wall.arrived[0, 0, 1]) == pytest.approx(.4, rel=1e-14)
    assert float(out.wall.collected[0, 0, 1]) == pytest.approx(.4*(1-reflection), rel=1e-14)
    assert float(out.wall.energy_in[0, 0, 1]) == pytest.approx(.2, rel=1e-14)
    assert float(out.wall.energy_out[0, 0, 1]) == pytest.approx(.05*reflection, rel=1e-14, abs=0.)
    assert float(jnp.sum(out.state.w)+jnp.sum(out.state.wall.collected)) == pytest.approx(.8, rel=1e-14)
    dead = np.asarray(out.state.w) == 0
    np.testing.assert_array_equal(out.state.u[dead], np.zeros((dead.sum(), 3)))
    np.testing.assert_array_equal(out.state.qm[dead], np.zeros(dead.sum()))


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("boundary", ["periodic", "reflective"])
def test_volume_gauss_projection_has_a_measured_work_and_background(paired, boundary):
    domain = Domain(length=1., cells=16, time_step=1e-4, particle_bc=boundary, field_bc=boundary)
    source = Source(rate=2e-8, drift=(0., 0., 0.), emit=3)
    populations = [Species("positive", 9, 1/e_charge, 1., 0., source=source)]
    if paired:
        populations.append(Species("negative", 9, -1/e_charge, 2., 0., source=source))
    sim = Simulation(domain, populations, Solver(model="electrostatic"))
    initial, _ = sim.initial_state(random.PRNGKey(0))
    born = sim._volume_births(initial)
    Ex, rho = np.asarray(born.E[:, 0]), np.asarray(born.rho)
    rhs = (rho-rho.mean())/epsilon_0
    scale = source.rate*domain.dt/epsilon_0
    left = np.roll(Ex, 1) if boundary == "periodic" else np.r_[0., Ex[:-1]]
    np.testing.assert_allclose((Ex-left)/domain.dx, rhs, atol=1e-14*scale)
    if boundary == "periodic":
        assert abs(Ex.mean()) < 1e-14*scale
    work = float(jnp.sum(born.wall.birth_budget[:, 5]))
    energy = .5*epsilon_0*domain.dx*np.dot(Ex, Ex)
    assert abs(work-energy) < 1e-13*epsilon_0*scale**2
    if paired:
        assert np.max(np.abs(Ex)) < 1e-14*scale
        assert float(born.wall.birth_budget[0, 5]) > 0
        assert float(born.wall.birth_budget[1, 5]) < 0
    else:
        assert rho.mean() > 0 and work > 0
    out = sim.run(2).validate()
    assert float(jnp.max(gauss_residual(out))) < 1e-12
    assert float(jnp.max(charge_balance(out))) < 1e-12


def test_volume_pulse_refinement_and_weight_derivatives():
    positions = []
    for dt in (.1, .05):
        steps = round(.6/dt)
        domain = Domain(length=1., cells=8, time_step=dt)
        source = Source(rate=2., drift=(.1, 0., 0.), emit=1, every=2)
        species = Species("neutral", 12, 0., 1., 0., source=source)
        out = Simulation(domain, [species], Solver(model="electrostatic")).run(steps).validate()
        assert float(jnp.sum(out.state.w)) == pytest.approx(1.2, rel=1e-14)
        live = np.asarray(out.state.w) > 0
        mean = float(jnp.mean(out.x[-1, live, 0]))
        assert mean == pytest.approx(.1*(.6+2*dt)/2, rel=1e-14)
        positions.append(mean)
    assert positions[1]-.03 == pytest.approx((positions[0]-.03)/2, rel=1e-13)

    def weight(rate, dt):
        species = Species("neutral", 12, 0., 1., 0., source=Source(rate=rate, emit=1, every=2))
        return Simulation(Domain(length=1., cells=8, time_step=dt), [species],
                          Solver(model="electrostatic")).run(6).state.wall.birth_budget[0, 0]

    derivative = jax.jit(jax.grad(weight, argnums=(0, 1)))(2., .1)
    np.testing.assert_allclose(derivative, [.6, 12.], rtol=1e-14, atol=0)


def test_volume_births_take_the_full_first_boris_rotation():
    """A birth at t=0 receives one full kick, not the reservoir's backdated velocity."""
    dt = .1
    domain = Domain(length=1., cells=8, time_step=dt, length_y=1., length_z=1.)
    velocity = np.array([1., .3, .4])
    species = Species("charged", 2, 1/e_charge, 1., 0.,
                      source=Source(rate=1e-30, drift=velocity, emit=1))
    marker = Species("passive", 1, 0., 1., 1., vth=0.)
    B = jnp.zeros((8, 3)).at[:, 2].set(1.)
    out = Simulation(domain, [species, marker], Solver(model="electrostatic"), external_B=B).run(1).validate()
    index = int(np.flatnonzero(np.asarray(out.weight[0, :2]) > 0)[0])
    angle = 2*np.arctan(dt/2)
    expected = np.array([velocity[0]*np.cos(angle)+velocity[1]*np.sin(angle),
                         velocity[1]*np.cos(angle)-velocity[0]*np.sin(angle), velocity[2]])
    np.testing.assert_allclose(out.v[0, index], expected, rtol=1e-14, atol=0)
    np.testing.assert_allclose(out.x[0, index], .5*dt*(velocity+expected), atol=1e-16)
    np.testing.assert_array_equal(out.state.wall.birth_budget[1], np.zeros(6))


def test_volume_capacity_and_unsupported_models_fail_explicitly():
    source = Source(rate=1., emit=1)
    species = Species("neutral", 1, 0., 1., 0., source=source)
    sim = Simulation(Domain(length=1., cells=8, time_step=.1), [species], Solver(model="electrostatic"))
    with pytest.raises(RuntimeError, match="capacity"):
        sim.run(2, store_particles=False, snapshot_steps=()).validate()
    for solver in (Solver(), Solver(algorithm="implicit", model="electrostatic"),
                   Solver(model="electrostatic", relativistic=True)):
        with pytest.raises(ValueError, match="Source"):
            Simulation(sim.domain, [species], solver)
    for kwargs in ({"rate": -1.}, {"rate": np.nan}, {"rate": 1., "vth": -.1}, {"rate": 1., "vth": np.nan},
                   {"rate": 1., "vth": (0., np.inf, 0.)}, {"rate": 1., "drift": (np.inf, 0., 0.)},
                   {"rate": jnp.ones(2)}, {"model": "volume"},
                   {"rate": 1., "profile": "linear"},
                   {"rate": 1., "profile": "cosine", "profile_amplitude": 1.01},
                   {"rate": 1., "profile": "cosine_half", "profile_amplitude": -1.5},
                   {"rate": 1., "profile": "cosine", "profile_amplitude": np.nan},
                   {"rate": 1., "profile": "cosine", "profile_amplitude": jnp.ones(2)},
                   {"rate": 1., "profile_amplitude": 0.2},
                   {"density": 1., "vth": 1e5, "profile": "cosine", "profile_amplitude": 0.5},
                   {"density": 1., "vth": 1e5, "profile_amplitude": 0.2}):
        with pytest.raises(ValueError):
            Source(emit=1, **kwargs)
    for count in (1.5, True, False, 0, -1):
        with pytest.raises(ValueError, match="whole positive"):
            Source(rate=1., emit=count)
    assert Source(rate=1., emit=np.int64(2)).emit == 2
    with pytest.raises(ValueError, match="crossing flux"):
        crossing_flux(source)
    with pytest.raises(ValueError, match="crossing distribution"):
        sample_crossing(random.PRNGKey(0), source, 1, 1.)
    idle = species.replace(density=1., source=source.replace(rate=0.))
    out = sim.replace(species=(idle,)).run(3).validate()
    np.testing.assert_array_equal(out.state.w, [1.])
    np.testing.assert_array_equal(out.state.wall.birth_budget, np.zeros((1, 6)))
    assert float(out.state.wall.overflow) == 0.


def test_traced_volume_controls_cannot_hide_invalid_rates_or_velocities():
    source = Source(rate=0., emit=1, vth=jnp.zeros(3))
    cosine_source = Source(rate=0., emit=1, vth=jnp.zeros(3), profile="cosine", profile_amplitude=0.)
    species = Species("neutral", 2, 0., 1., 0., source=source)
    sim = Simulation(Domain(length=1., cells=8, time_step=.1), [species], Solver(model="electrostatic"))

    @jax.jit
    def run(rate, velocity, thermal, amp):
        changed = source.replace(rate=rate, drift=(velocity, 0., 0.), vth=(thermal, 0., 0.),
                                 profile_amplitude=amp)
        return sim.replace(species=(species.replace(source=changed),)).run(1)

    @jax.jit
    def run_cosine(amp):
        changed = cosine_source.replace(profile_amplitude=amp)
        return sim.replace(species=(species.replace(source=changed),)).run(1)

    for rate, velocity, thermal, amp in ((-1., 0., 0., 0.), (np.nan, 0., 0., 0.), (0., np.nan, 0., 0.),
                                         (0., 0., -.1, 0.), (0., 0., np.nan, 0.), (0., 0., 0., .2)):
        with pytest.raises(RuntimeError, match="non-finite"):
            run(rate, velocity, thermal, amp).validate()
    for amp in (1.1, -1.1, np.nan, np.inf):
        with pytest.raises(RuntimeError, match="non-finite"):
            run_cosine(amp).validate()
    idle = run(0., 0., 0., 0.).validate()
    np.testing.assert_array_equal(idle.state.wall.birth_budget, np.zeros((1, 6)))
    assert run_cosine(0.5).validate().state.wall.birth_budget.shape == (1, 6)


def test_volume_and_reservoir_supply_keep_independent_budgets_in_one_run():
    domain = Domain(length=1., cells=8, time_step=.05, particle_bc="absorbing", field_bc=("open", "absorbing"))
    volume = Species("volume", 8, 0., 1., 0., source=Source(rate=2., drift=(1., 0., 0.), emit=2, every=2))
    reservoir = Species("reservoir", 8, 0., 2., 0.,
                        source=Source(density=3., drift=(.4, 0., 0.), emit=2, model="beam"))
    passive = Species("passive", 1, 0., 1., 0.)
    out = Simulation(domain, [volume, reservoir, passive], Solver(model="electrostatic")).run(2).validate()
    np.testing.assert_allclose(out.state.wall.birth_budget[:, 0], [.2, 0., 0.], rtol=1e-14, atol=0.)
    np.testing.assert_allclose(out.state.wall.injected[:, 0], [0., .12, 0.], rtol=1e-14, atol=0.)
    assert float(jnp.sum(out.state.w)) == pytest.approx(.32, rel=1e-14)
    assert float(jnp.sum(out.state.wall.arrived)) == 0.


def test_volume_inject_default_cold_uniform_unchanged():
    """Default volume_inject without key keeps exact cold-drift uniform sites bit-for-bit."""
    source = Source(rate=2.0, drift=(1.5, -0.5, 0.25), emit=8, every=2)
    n = 12
    x = jnp.zeros((n, 3))
    u = jnp.zeros((n, 3))
    w = jnp.zeros(n)
    qm = jnp.zeros(n)
    length, dt, dx = 2.0, 0.05, 0.25
    x1, u1, w1, qm1, weight, spill = volume_inject(source, (0, n), x, u, w, qm, 3.0, dt, length, dx)
    live = np.asarray(w1) > 0
    assert live.sum() == 8
    assert float(spill) == 0.0
    assert float(weight) == pytest.approx(2.0 * length * dt * 2 / 8, rel=0, abs=0)
    expected_x = -length / 2 + (np.arange(8) + 0.5) * length / 8
    np.testing.assert_array_equal(np.sort(np.asarray(x1[live, 0])), expected_x)
    np.testing.assert_array_equal(np.asarray(x1[live, 1:]), np.zeros((8, 2)))
    np.testing.assert_array_equal(np.asarray(u1[live]), np.tile([1.5, -0.5, 0.25], (8, 1)))
    np.testing.assert_array_equal(np.asarray(qm1[live]), np.full(8, 3.0))

    x2, u2, w2, qm2, weight2, spill2 = volume_inject(
        source, (0, n), x, u, w, qm, 3.0, dt, length, dx, key=random.PRNGKey(0))
    for a, b in ((x1, x2), (u1, u2), (w1, w2), (qm1, qm2), (weight, weight2), (spill, spill2)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    with pytest.raises(ValueError, match="PRNG key"):
        volume_inject(source.replace(vth=(1.0, 1.0, 1.0)), (0, n), x, u, w, qm, 3.0, dt, length, dx)


def test_volume_inject_thermal_moments_and_step_independence():
    """Thermal volume births sample drift + (vth / sqrt(2)) * N(0, I) with fresh keys per step and species."""
    emit = 40000
    drift = np.array([1.2e5, -0.4e5, 0.7e5])
    sigma = np.array([3.0e5, 2.0e5, 4.0e5])
    vth = tuple(np.sqrt(2.0) * sigma)
    source = Source(rate=1e18, vth=vth, drift=tuple(drift), emit=emit)
    x = jnp.zeros((emit, 3))
    u = jnp.zeros((emit, 3))
    w = jnp.zeros(emit)
    qm = jnp.zeros(emit)
    x1, u1, _, _, _, spill = jax.jit(volume_inject, static_argnums=(1,))(
        source, (0, emit), x, u, w, qm, -1.0, 1e-11, 1e-2, 1e-4, key=random.PRNGKey(7))
    assert float(spill) == 0.0
    assert bool(jnp.all(jnp.isfinite(x1))) and bool(jnp.all(jnp.isfinite(u1)))
    v = np.asarray(u1)
    # 5 standard errors on mean and sample variance for N = 40000
    np.testing.assert_allclose((v.mean(axis=0) - drift) / sigma, 0.0, atol=5.0 / np.sqrt(emit), rtol=0)
    np.testing.assert_allclose(v.var(axis=0), sigma ** 2, rtol=5.0 * np.sqrt(2.0 / emit), atol=0)

    # Multi-step run with two thermal species verifies independent RNG streams and exact energy/momentum ledgers
    domain = Domain(length=1.0, cells=8, time_step=0.05)
    sp_a = Species("a", 64, 0.0, 2.0, 0.0, source=Source(rate=2.0, vth=(1.0, 1.0, 1.0), drift=(0.2, 0.0, 0.0), emit=8))
    sp_b = Species("b", 64, 0.0, 3.0, 0.0, source=Source(rate=2.0, vth=(1.0, 1.0, 1.0), drift=(0.2, 0.0, 0.0), emit=8))
    out = Simulation(domain, [sp_a, sp_b], Solver(model="electrostatic")).run(3, seed=4).validate()
    # Check successive pulses of sp_a and paired pulses of sp_a vs sp_b are not identical draws
    v_step0 = np.asarray(out.v[0, :64])[np.asarray(out.weight[0, :64]) > 0]
    v_step1_all = np.asarray(out.v[1, :64])[np.asarray(out.weight[1, :64]) > 0]
    v_b_step0 = np.asarray(out.v[0, 64:])[np.asarray(out.weight[0, 64:]) > 0]
    assert v_step0.shape == (8, 3) and v_step1_all.shape == (16, 3)
    assert not np.allclose(np.sort(v_step0[:, 0]), np.sort(v_b_step0[:, 0]))
    # New particles born on step 1 must differ from step 0 particles
    step1_new = np.asarray(out.v[1, :64])[(np.asarray(out.weight[1, :64]) > 0) & (np.asarray(out.weight[0, :64]) == 0)]
    assert step1_new.shape == (8, 3)
    assert not np.allclose(np.sort(v_step0[:, 0]), np.sort(step1_new[:, 0]))
    # Exact energy & momentum ledger match (neutral particles -> zero field work, exact conservation)
    live_a = np.asarray(out.weight[-1, :64]) > 0
    w_a = np.asarray(out.weight[-1, :64])[live_a]
    v_a = np.asarray(out.v[-1, :64])[live_a]
    ke_a = 0.5 * 2.0 * np.sum(w_a * np.sum(v_a ** 2, axis=1))
    mom_a = 2.0 * np.sum(w_a[:, None] * v_a, axis=0)
    assert float(out.state.wall.birth_budget[0, 1]) == pytest.approx(ke_a, rel=1e-13, abs=0)
    np.testing.assert_allclose(np.asarray(out.state.wall.birth_budget[0, 2:5]), mom_a, rtol=1e-13, atol=1e-14)
    assert float(jnp.max(jnp.abs(energy_balance(out)))) < 1e-12


@pytest.mark.parametrize("profile", ["cosine", "cosine_half"])
@pytest.mark.parametrize("amp", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_volume_inject_cosine_profile_histogram_and_moments(profile, amp):
    """Quiet cosine quantiles match 1 + a*cos(2*pi*x/L) (full) and 1 + a*cos(pi*(x+L/2)/L) (half)."""
    emit = 4096
    length = 3.0
    source = Source(rate=1.0, emit=emit, profile=profile, profile_amplitude=amp)
    x0 = jnp.zeros((emit, 3))
    u0 = jnp.zeros((emit, 3))
    w0 = jnp.zeros(emit)
    qm0 = jnp.zeros(emit)
    x1, _, w1, _, _, spill = jax.jit(volume_inject, static_argnums=(1,))(
        source, (0, emit), x0, u0, w0, qm0, 0.0, 0.1, length, length / 16)
    assert float(spill) == 0.0
    xs = np.asarray(x1[:, 0])
    assert np.all(xs > -length / 2) and np.all(xs < length / 2)
    assert float(jnp.sum(w1)) == pytest.approx(1.0 * length * 0.1, rel=1e-14)

    # Check bin counts against exact analytic bin integrals
    nbins = 16
    edges = np.linspace(-length / 2, length / 2, nbins + 1)
    counts, _ = np.histogram(xs, bins=edges)
    u_edges = (edges + length / 2) / length
    if profile == "cosine":
        cdf = u_edges - (amp / (2.0 * np.pi)) * np.sin(2.0 * np.pi * u_edges)
        expected_mean = 0.0
        expected_x2 = length ** 2 * (1.0 / 12.0 - amp / (2.0 * np.pi ** 2))
        cos_moment = float(np.mean(np.cos(2.0 * np.pi * xs / length)))
    else:
        cdf = u_edges + (amp / np.pi) * np.sin(np.pi * u_edges)
        expected_mean = -2.0 * amp * length / (np.pi ** 2)
        expected_x2 = None
        cos_moment = float(np.mean(np.cos(np.pi * (xs + length / 2) / length)))
    expected_counts = emit * np.diff(cdf)
    # Stratified quantiles hit every bin count within +-1 particle
    assert np.max(np.abs(counts - expected_counts)) <= 1.0
    assert float(np.mean(xs)) == pytest.approx(expected_mean, abs=1e-3 * length)
    assert cos_moment == pytest.approx(0.5 * amp, abs=1e-3)
    if expected_x2 is not None:
        assert float(np.mean(xs ** 2)) == pytest.approx(expected_x2, abs=1e-3 * length ** 2)


@pytest.mark.parametrize("profile", ["cosine", "cosine_half"])
def test_volume_profile_and_vth_derivatives_match_finite_differences(profile):
    """AD through profile_amplitude (custom_jvp) and vth (reparameterization) matches central differences."""
    emit = 16
    length = 2.0
    x0 = jnp.zeros((emit, 3))
    u0 = jnp.zeros((emit, 3))
    w0 = jnp.zeros(emit)
    qm0 = jnp.zeros(emit)
    key = random.PRNGKey(3)

    def objective(amp, vth):
        src = Source(rate=1.0, vth=(vth, vth, vth), drift=(0.5, -0.2, 0.1), emit=emit,
                     profile=profile, profile_amplitude=amp)
        x1, u1, _, _, _, _ = volume_inject(src, (0, emit), x0, u0, w0, qm0, 0.0, 0.1, length, 0.1, key=key)
        return jnp.mean(x1[:, 0] ** 2 + x1[:, 0] + 0.5 * jnp.sum(u1 ** 2, axis=1))

    amp0, vth0 = 0.4, 1.3
    d_amp, d_vth = jax.jit(jax.grad(objective, argnums=(0, 1)))(amp0, vth0)
    eps = 1e-6
    fd_amp = (float(objective(amp0 + eps, vth0)) - float(objective(amp0 - eps, vth0))) / (2 * eps)
    fd_vth = (float(objective(amp0, vth0 + eps)) - float(objective(amp0, vth0 - eps))) / (2 * eps)
    assert float(d_amp) == pytest.approx(fd_amp, rel=1e-7, abs=1e-10)
    assert float(d_vth) == pytest.approx(fd_vth, rel=1e-7, abs=1e-10)


def test_volume_maintained_half_sheath_smoke():
    """Paired thermal cosine_half volume sources run cleanly in a half-domain sheath under jax.jit."""
    Te = 1.0
    n0 = 1e14
    mass_i = 100.0 * mass_electron
    sigma_e = np.sqrt(Te * e_charge / mass_electron)
    sigma_i = np.sqrt(Te * e_charge / mass_i)
    wpe = np.sqrt(n0 * e_charge ** 2 / (epsilon_0 * mass_electron))
    lD = sigma_e / wpe
    length = 12.0 * lD
    dt = 0.1 / wpe
    # Choose volumetric rate comparable to ion acoustic loss rate c_s * n0 / L
    rate = 0.5 * n0 * sigma_i / length
    capacity = 4000
    emit = 32
    domain = Domain(length=length, cells=24, time_step=dt,
                    particle_bc=("reflective", "absorbing"),
                    field_bc=("reflective", "absorbing"))
    src_e = Source(rate=rate, vth=(np.sqrt(2.0) * sigma_e,) * 3, emit=emit, every=2,
                   profile="cosine_half", profile_amplitude=0.5)
    src_i = Source(rate=rate, vth=(np.sqrt(2.0) * sigma_i,) * 3, emit=emit, every=2,
                   profile="cosine_half", profile_amplitude=0.5)
    elc = Species("electrons", capacity, -1.0, mass_electron, n0, (np.sqrt(2.0) * sigma_e,) * 3,
                  active=capacity // 4, sampling="low_noise", source=src_e)
    ion = Species("ions", capacity, 1.0, mass_i, n0, (np.sqrt(2.0) * sigma_i,) * 3,
                  active=capacity // 4, sampling="low_noise", source=src_i)
    sim = Simulation(domain, [elc, ion], Solver(model="electrostatic"))

    out = jax.jit(lambda s: s.run(60, seed=0, store_every=20, store_particles=False))(sim).validate()
    assert float(out.state.wall.overflow) == 0.0
    assert float(jnp.max(gauss_residual(out))) < 1e-12
    assert float(jnp.max(charge_balance(out))) < 1e-12
    # Paired identical cosine_half sites inject zero net charge at birth
    assert float(jnp.sum(out.state.wall.birth_budget[:, 5])) == pytest.approx(0.0, abs=1e-12)
    # Wall at x = +L/2 charges negative relative to symmetry plane at x = -L/2
    phi = np.asarray(potential(out))
    assert phi[-1, -1] < 0.0


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("emit", [1, 3])
def test_volume_cosine_midpoint_exact_at_and_near_minus_one(x64, emit):
    """Full-cosine odd-emit midpoint stays exactly at x = 0 with dx/da = 0 at and near a = -1."""
    mid = emit // 2
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        base = Source(rate=1.0, emit=emit, profile="cosine", profile_amplitude=0.0)
        length = jnp.asarray(1.0, dtype=dtype)

        @jax.jit
        def mid_pos(a):
            return _volume_positions(base.replace(profile_amplitude=a), length)[mid]

        val_and_grad = jax.jit(jax.value_and_grad(mid_pos))
        amps = (-1.0, -1.0 + 1e-12, -1.0 + 1e-6, 0.0, 0.5) if x64 else (-1.0, -1.0 + 1e-5, 0.0, 0.5)
        for amp in amps:
            val, grad = val_and_grad(jnp.asarray(amp, dtype=dtype))
            assert float(val) == 0.0
            assert float(grad) == 0.0

        if emit == 3:
            sites = jax.jit(lambda a: _volume_positions(base.replace(profile_amplitude=a), length))(
                jnp.asarray(-1.0, dtype=dtype))
            assert float(sites[1]) == 0.0
            assert float(sites[0]) == pytest.approx(-float(sites[2]), rel=1e-6 if not x64 else 1e-14, abs=0)


@pytest.mark.parametrize("partitionable", [True, False])
def test_volume_legacy_four_key_rng_streams_and_cold_budget_preserved(partitionable):
    """Cold volume runs keep exact 4-key step splits and legacy cold birth_budget rounding."""
    with jax.threefry_partitionable(partitionable):
        key0 = random.PRNGKey(11)
        expected_split = random.split(key0, 4)
        actual_split = Simulation._split_step_key(key0)
        assert len(actual_split) == 4
        for a, b in zip(actual_split, expected_split):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

        domain = Domain(length=1.0, cells=8, time_step=0.05,
                        particle_bc="absorbing", field_bc=("open", "absorbing"))
        drift = (0.3, -0.7, 0.11)
        mass = 1.7
        cold_vol = Species("cold_vol", 16, 0.0, mass, 0.0,
                           source=Source(rate=2.3, drift=drift, emit=3, every=2))
        reservoir = Species("reservoir", 32, 0.0, 1.0, 0.0,
                            source=Source(density=3.0, vth=(0.5, 0.5, 0.5), emit=4))
        sim_pair = Simulation(domain, [cold_vol, reservoir], Solver(model="electrostatic"))
        sim_res = Simulation(domain, [cold_vol.replace(source=None), reservoir], Solver(model="electrostatic"))
        init_pair, _ = sim_pair.initial_state(random.PRNGKey(5))
        out_pair = sim_pair.run(4, seed=5).validate()
        out_res = sim_res.run(4, seed=5).validate()
        # Adding a cold volume source must not perturb the reservoir's RNG draws or final step key
        expected_key = init_pair.key
        for _ in range(4):
            expected_key = random.split(expected_key, 4)[0]
        np.testing.assert_array_equal(np.asarray(out_pair.state.key), np.asarray(expected_key))
        np.testing.assert_array_equal(np.asarray(out_pair.state.key), np.asarray(out_res.state.key))
        np.testing.assert_array_equal(np.asarray(out_pair.v[:, 16:]), np.asarray(out_res.v[:, 16:]))

        # Cold birth_budget matches legacy total * (0.5 * mass * sum(drift**2)) rounding bit-for-bit
        weight = jnp.asarray(2.3 * 1.0 * 0.05 * 2 / 3)
        total = weight * 3
        dvec = jnp.asarray(drift)
        one_pulse = jnp.r_[total, total * .5 * mass * jnp.sum(dvec ** 2), total * mass * dvec, 0.0]
        expected_budget = jnp.zeros(6) + one_pulse + one_pulse
        np.testing.assert_array_equal(np.asarray(out_pair.state.wall.birth_budget[0]), np.asarray(expected_budget))
