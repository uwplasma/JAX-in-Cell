"""
    Someone needs to look through these tests and make sure they cover the
    intended cases, and that the expected results are correct.
    
    They were written using Codex and seem reasonable to me,
    but I haven't gone through the functions being tested myself to verify
    the intended behavior.
"""

import pytest
import numpy as np
import jax.numpy as jnp
from jax import vmap
from numpy.testing import assert_allclose

from jaxincell._filters import filter_scalar_field, filter_vector_field
from jaxincell._boundary_conditions import set_BC_single_particle_positions
from jaxincell._particles import fields_to_particles_grid
from jaxincell._sources import (
    calculate_charge_density,
    charge_density_BCs,
    current_density,
    current_density_periodic_CN,
    get_S2_weights_and_indices_periodic_CN,
    single_particle_charge_density,
)


def test_get_S2_weights_and_indices_periodic_CN_wraps_and_normalizes():
    """Test jaxincell._sources.get_S2_weights_and_indices_periodic_CN.

    Cases covered:
    - particles near the left and right edges wrap indices modulo grid_size.
    - weights sum to one for center, half-cell, and edge-adjacent positions.
    - the nearest-node rounding behavior is documented with hand-computable positions.
    """
    dx = 1.0
    grid_start = 0.0
    grid_size = 5

    indices, weights = get_S2_weights_and_indices_periodic_CN(
        0.0,
        dx,
        grid_start,
        grid_size,
    )
    assert_allclose(indices, jnp.array([4, 0, 1]), atol=0)
    assert_allclose(weights, jnp.array([0.125, 0.75, 0.125]))
    assert_allclose(jnp.sum(weights), 1.0)

    indices, weights = get_S2_weights_and_indices_periodic_CN(
        0.5,
        dx,
        grid_start,
        grid_size,
    )
    assert_allclose(indices, jnp.array([4, 0, 1]), atol=0)
    assert_allclose(weights, jnp.array([0.0, 0.5, 0.5]))
    assert_allclose(jnp.sum(weights), 1.0)

    indices, weights = get_S2_weights_and_indices_periodic_CN(
        -0.25,
        dx,
        grid_start,
        grid_size,
    )
    assert_allclose(indices, jnp.array([4, 0, 1]), atol=0)
    assert_allclose(weights, jnp.array([0.28125, 0.6875, 0.03125]))
    assert_allclose(jnp.sum(weights), 1.0)

    indices, weights = get_S2_weights_and_indices_periodic_CN(
        4.9,
        dx,
        grid_start,
        grid_size,
    )
    assert_allclose(indices, jnp.array([4, 0, 1]), atol=0)
    assert_allclose(weights, jnp.array([0.18, 0.74, 0.08]))
    assert_allclose(jnp.sum(weights), 1.0)


@pytest.mark.parametrize(
    "position, bc_left, bc_right, expected",
    [
        (0.25, 0, 0, (0.0, 0.0625)),
        (0.25, 1, 1, (0.0625, 0.0)),
        (0.25, 2, 2, (0.0, 0.0)),
        (2.75, 0, 0, (0.0625, 0.0)),
        (2.75, 1, 1, (0.0, 0.0625)),
        (2.75, 2, 2, (0.0, 0.0)),
    ],
)
def test_charge_density_BCs_for_particle_boundary_modes(
    position,
    bc_left,
    bc_right,
    expected,
):
    """Test jaxincell._sources.charge_density_BCs.

    Cases covered:
    - periodic boundaries exchange edge spillover charge between endpoints.
    - reflective boundaries keep spillover on the same endpoint.
    - absorbing boundaries drop spillover charge.
    """
    left_charge, right_charge = charge_density_BCs(
        bc_left,
        bc_right,
        position,
        dx=1.0,
        grid=jnp.array([0.0, 1.0, 2.0, 3.0]),
        charge=2.0,
    )

    assert_allclose(jnp.array([left_charge, right_charge]), jnp.array(expected))


def test_single_particle_charge_density_shape_function_and_boundaries():
    """Test jaxincell._sources.single_particle_charge_density.

    Cases covered:
    - particle exactly on a grid point deposits the expected quadratic S2 stencil.
    - particle halfway between grid points deposits symmetric weights.
    - nonperiodic boundary modes affect only endpoint cells.
    """
    dx = 1.0
    grid = jnp.arange(5.0)
    charge = 2.0

    on_grid = single_particle_charge_density(
        2.0,
        charge,
        dx,
        grid,
        particle_BC_left=2,
        particle_BC_right=2,
    )
    assert_allclose(on_grid, jnp.array([0.0, 0.25, 1.5, 0.25, 0.0]))

    halfway = single_particle_charge_density(
        2.5,
        charge,
        dx,
        grid,
        particle_BC_left=2,
        particle_BC_right=2,
    )
    assert_allclose(halfway, jnp.array([0.0, 0.0, 1.0, 1.0, 0.0]))

    periodic = single_particle_charge_density(0.25, charge, dx, grid, 0, 0)
    reflective = single_particle_charge_density(0.25, charge, dx, grid, 1, 1)
    absorbing = single_particle_charge_density(0.25, charge, dx, grid, 2, 2)

    assert_allclose(periodic, jnp.array([1.375, 0.5625, 0.0, 0.0, 0.0625]))
    assert_allclose(reflective, jnp.array([1.4375, 0.5625, 0.0, 0.0, 0.0]))
    assert_allclose(absorbing, jnp.array([1.375, 0.5625, 0.0, 0.0, 0.0]))


def test_calculate_charge_density_sums_particles_and_filters():
    """Test jaxincell._sources.calculate_charge_density.

    Cases covered:
    - two particles with opposite charges sum to the manual per-particle deposition.
    - filter_passes=0 returns the unfiltered deposition.
    - nonzero filter settings match filter_scalar_field applied to the unfiltered result.
    """
    dx = 1.0
    grid = jnp.arange(6.0)
    xs = jnp.array([[2.0], [3.25]])
    qs = jnp.array([[2.0], [-1.0]])

    manual = (
        single_particle_charge_density(xs[0, 0], qs[0, 0], dx, grid, 0, 0)
        + single_particle_charge_density(xs[1, 0], qs[1, 0], dx, grid, 0, 0)
    )
    deposited = calculate_charge_density(
        xs,
        qs,
        dx,
        grid,
        particle_BC_left=0,
        particle_BC_right=0,
        filter_passes=0,
        filter_alpha=0.5,
        filter_strides=(1,),
    )
    assert_allclose(deposited, manual)

    canceling = calculate_charge_density(
        jnp.array([[2.0], [2.0]]),
        jnp.array([[2.0], [-2.0]]),
        dx,
        grid,
        particle_BC_left=0,
        particle_BC_right=0,
        filter_passes=0,
        filter_alpha=0.5,
        filter_strides=(1,),
    )
    assert_allclose(canceling, jnp.zeros_like(grid))

    filtered = calculate_charge_density(
        xs,
        qs,
        dx,
        grid,
        particle_BC_left=0,
        particle_BC_right=0,
        filter_passes=2,
        filter_alpha=0.4,
        filter_strides=(1,),
        field_BC_left=1,
        field_BC_right=1,
    )
    expected_filtered = filter_scalar_field(
        manual,
        passes=2,
        alpha=0.4,
        strides=(1,),
        bc_left=1,
        bc_right=1,
    )
    assert_allclose(filtered, expected_filtered)


def test_current_density_continuity_and_transverse_components():
    """Test jaxincell._sources.current_density.

    Cases covered:
    - x-current from staggered particle positions is consistent with charge-density change over dt.
    - y and z components use the S2 shape on the electric faces.
    - filtering and nonperiodic boundary conditions are applied to the vector current field.
    """
    dx = 1.0
    dt = 0.2
    grid = jnp.arange(8.0)
    grid_start = grid[0] - dx / 2
    xs_nminushalf = jnp.array([[3.0]])
    xs_n = jnp.array([[3.1]])
    xs_nplushalf = jnp.array([[3.2]])
    vs_n = jnp.array([[0.0, 0.5, -0.25]])
    qs = jnp.array([[2.0]])

    unfiltered = current_density(
        xs_nminushalf,
        xs_n,
        xs_nplushalf,
        vs_n,
        qs,
        dx,
        dt,
        grid,
        grid_start,
        particle_BC_left=0,
        particle_BC_right=0,
        filter_passes=0,
        filter_alpha=0.5,
        filter_strides=(1,),
        field_BC_left=0,
        field_BC_right=0,
    )

    rho_minus = single_particle_charge_density(
        xs_nminushalf[0, 0],
        qs[0, 0],
        dx,
        grid,
        0,
        0,
    )
    rho_plus = single_particle_charge_density(
        xs_nplushalf[0, 0],
        qs[0, 0],
        dx,
        grid,
        0,
        0,
    )
    charge_change = (rho_plus - rho_minus) / dt
    discrete_divergence = (unfiltered[:, 0] - jnp.roll(unfiltered[:, 0], 1)) / dx
    assert_allclose(charge_change + discrete_divergence, jnp.zeros_like(grid), atol=1e-12)

    rho_n = single_particle_charge_density(xs_n[0, 0], qs[0, 0], dx, grid + dx / 2, 0, 0)
    assert_allclose(unfiltered[:, 1], rho_n * vs_n[0, 1])
    assert_allclose(unfiltered[:, 2], rho_n * vs_n[0, 2])
    assert unfiltered.shape == (len(grid), 3)

    filtered = current_density(
        xs_nminushalf,
        xs_n,
        xs_nplushalf,
        vs_n,
        qs,
        dx,
        dt,
        grid,
        grid_start,
        particle_BC_left=1,
        particle_BC_right=1,
        filter_passes=2,
        filter_alpha=0.4,
        filter_strides=(1,),
        field_BC_left=1,
        field_BC_right=1,
    )
    unfiltered_reflective = current_density(
        xs_nminushalf,
        xs_n,
        xs_nplushalf,
        vs_n,
        qs,
        dx,
        dt,
        grid,
        grid_start,
        particle_BC_left=1,
        particle_BC_right=1,
        filter_passes=0,
        filter_alpha=0.4,
        filter_strides=(1,),
        field_BC_left=1,
        field_BC_right=1,
    )
    expected_filtered = filter_vector_field(
        unfiltered_reflective,
        passes=2,
        alpha=0.4,
        strides=(1,),
        bc_left=1,
        bc_right=1,
    )
    assert_allclose(filtered, expected_filtered)


def test_transverse_current_preserves_phase_on_periodic_faces():
    # One particle per face with a transverse Fourier mode. The exact S2
    # response is a real multiplier from the weights (1/8, 3/4, 1/8).
    size, dx = 16, 0.25
    grid = (jnp.arange(size) + 0.5 - size / 2) * dx
    x = (grid + dx / 2)[:, None]
    kdx = 2 * jnp.pi * 3 / size
    phase = kdx * jnp.arange(size)
    v = jnp.stack([jnp.zeros(size), jnp.cos(phase), jnp.sin(phase)], axis=1)
    q = jnp.full_like(x, dx)
    current = current_density(x, x, x, v, q, dx, 0.1, grid, grid[0] - dx / 2, 0, 0,
                              filter_passes=0)
    assert_allclose(current, (0.75 + 0.25 * jnp.cos(kdx)) * v, atol=1e-13, rtol=0)


@pytest.mark.parametrize("left,right", [(0, 0), (1, 1), (2, 2), (1, 2), (2, 1)])
def test_transverse_current_is_adjoint_to_electric_gather(left, right):
    # Include exact walls and both ghost layers of the left face stencil.
    size, dx = 8, 0.25
    grid = (jnp.arange(size) + 0.5 - size / 2) * dx
    x_coords = jnp.array([-1., -.98, -.86, -.23, .16, .95, 1.])
    x = jnp.zeros((len(x_coords), 3)).at[:, 0].set(x_coords)
    rng = np.random.default_rng(489)
    q = jnp.asarray(rng.normal(size=(len(x), 1)))
    v = jnp.asarray(rng.normal(size=(len(x), 3)))
    field = jnp.asarray(rng.normal(size=(size, 3)))
    current = current_density(x, x, x, v, q, dx, 0.1, grid, grid[0] - dx / 2, 1, 1,
                              filter_passes=0, field_BC_left=left, field_BC_right=right)

    def gather(position):
        return fields_to_particles_grid(
            position, field, jnp.zeros((size + 3, 3)), {"x": dx}, {"x": grid},
            0.5, ("x",), left, right,
        )[0]

    grid_work = dx * jnp.sum(field[:, 1:] * current[:, 1:], axis=0)
    particle_work = jnp.sum(q * v[:, 1:] * vmap(gather)(x)[:, 1:], axis=0)
    assert_allclose(grid_work, particle_work, atol=1e-13, rtol=0)
    if left != 2 and right != 2:
        assert_allclose(dx * current[:, 1:].sum(axis=0), (q * v[:, 1:]).sum(axis=0),
                        atol=1e-13, rtol=0)


def test_current_density_periodic_CN_accumulates_wrapped_particles():
    """Test jaxincell._sources.current_density_periodic_CN.

    Cases covered:
    - one particle matches manual S2-weighted current deposition.
    - multiple particles landing on the same grid index accumulate contributions.
    - particles outside the principal cell wrap periodically.
    """
    dx = 1.0
    grid_start = 0.0
    grid_size = 5

    one_particle = current_density_periodic_CN(
        xs_n=jnp.array([[0.0]]),
        vs_n=jnp.array([[1.0, 2.0, -3.0]]),
        qs=jnp.array([[2.0]]),
        dx=dx,
        grid_start=grid_start,
        grid_size=grid_size,
    )
    expected = jnp.zeros((grid_size, 3))
    expected = expected.at[4].set(jnp.array([0.25, 0.5, -0.75]))
    expected = expected.at[0].set(jnp.array([1.5, 3.0, -4.5]))
    expected = expected.at[1].set(jnp.array([0.25, 0.5, -0.75]))
    assert_allclose(one_particle, expected)

    wrapped_particles = current_density_periodic_CN(
        xs_n=jnp.array([[0.0], [5.0]]),
        vs_n=jnp.array([[1.0, 2.0, -3.0], [4.0, -2.0, 0.5]]),
        qs=jnp.array([[2.0], [1.0]]),
        dx=dx,
        grid_start=grid_start,
        grid_size=grid_size,
    )
    expected = jnp.zeros((grid_size, 3))
    first = jnp.array([2.0, 4.0, -6.0])
    second = jnp.array([4.0, -2.0, 0.5])
    expected = expected.at[4].add(0.125 * (first + second))
    expected = expected.at[0].add(0.75 * (first + second))
    expected = expected.at[1].add(0.125 * (first + second))
    assert_allclose(wrapped_particles, expected)


@pytest.mark.parametrize("grid_size", [9, 20, 35, 70, 100])
@pytest.mark.parametrize("boundary", [0, 1])
def test_exact_wall_charge_is_conserved_with_endpoint_rounding(grid_size, boundary):
    dx = 1. / grid_size
    grid = jnp.linspace(-.5 + dx / 2, .5 - dx / 2, grid_size)
    for x in [-.5, np.nextafter(-.5, np.inf), np.nextafter(.5, -np.inf), .5]:
        rho = calculate_charge_density(jnp.array([[x]]), jnp.array([[1.]]), dx, grid,
                                       boundary, boundary, filter_passes=0)
        assert_allclose(jnp.sum(rho) * dx, 1., rtol=0, atol=2e-14)
        if x in [-.5, .5]:
            expected = jnp.zeros(grid_size)
            if boundary == 0:
                expected = expected.at[0].set(.5).at[-1].set(.5)
            else:
                expected = expected.at[0 if x < 0 else -1].set(1.)
            assert_allclose(rho * dx, expected, rtol=0, atol=2e-14)


@pytest.mark.parametrize("grid_size", [9, 20, 35, 100])
def test_periodic_current_preserves_continuity_at_exact_wall(grid_size):
    dx = 1. / grid_size
    grid = jnp.linspace(-.5 + dx / 2, .5 - dx / 2, grid_size)
    dt = .1
    start, end = jnp.array([[-.5 + .1 * dx]]), jnp.array([[-.5]])
    q = jnp.array([[1.]])
    current = current_density(start, start, end, jnp.array([[-.1 * dx / dt, 0., 0.]]),
                              q, dx, dt, grid, grid[0] - dx / 2, 0, 0, filter_passes=0)
    rho_start = calculate_charge_density(start, q, dx, grid, 0, 0, filter_passes=0)
    rho_end = calculate_charge_density(end, q, dx, grid, 0, 0, filter_passes=0)
    residual = rho_end - rho_start + dt * (current[:, 0] - jnp.roll(current[:, 0], 1)) / dx
    assert_allclose(residual * dx, 0., rtol=0, atol=2e-14)


@pytest.mark.parametrize("grid_size", [9, 20, 35, 100])
def test_periodic_one_ulp_outside_is_wrapped_before_charge_deposit(grid_size):
    dx = 1. / grid_size
    grid = jnp.linspace(-.5 + dx / 2, .5 - dx / 2, grid_size)
    for x in [np.nextafter(-.5, -np.inf), np.nextafter(.5, np.inf)]:
        mapped = set_BC_single_particle_positions(jnp.array([x, 0., 0.]), dx, grid, 1., 1., 1., 0, 0)
        rho = calculate_charge_density(mapped[None, :], jnp.array([[1.]]), dx, grid, 0, 0, filter_passes=0)
        assert -.5 <= mapped[0] <= .5
        assert_allclose(jnp.sum(rho) * dx, 1., rtol=0, atol=2e-14)
