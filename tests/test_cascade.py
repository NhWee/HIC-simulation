"""Hadronic afterburner (hic.hadronic_cascade): conservation laws, collision rate, and the no-collision limit."""
import math

import numpy as np

from hic import hadronic_cascade as hc
from hic.hadrons import hadron_table


def _thermal_box(names, count, temperature, size, rng):
    from hic.blender_event_pipeline import sample_thermal_magnitudes

    states, index = hadron_table()
    state = np.asarray([index[names[k % len(names)]] for k in range(count)])
    mass = np.asarray([states[s].mass for s in state])
    p = sample_thermal_magnitudes(mass, temperature, rng)
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    momentum = np.column_stack((np.sqrt(p**2 + mass**2), p[:, None] * direction))
    position = rng.uniform(-size / 2, size / 2, (count, 3))
    return state, momentum, position, np.zeros(count)


def test_collisions_and_annihilation_conserve_four_momentum_and_charges():
    rng = np.random.default_rng(2)
    state, momentum, position, time = _thermal_box(["pi+", "pi-", "pi0", "K+", "p", "anti-p", "n", "Lambda"], 3000, 0.16, 6.0, rng)
    settings = hc.CascadeSettings(n_test=1, dt=0.2, t_end=3.0, cross_section_scale=3.0)
    result = hc.run_cascade(state, momentum, position, time, rng, settings, decay_remaining=False)
    states, _ = hadron_table()

    def totals(s, p):
        return (p.sum(axis=0), sum(states[i].charge for i in s), sum(states[i].baryon for i in s),
                sum(states[i].strangeness for i in s))

    before, after = totals(state, momentum), totals(result.state, result.momentum)
    assert result.collisions > 500 and result.annihilations > 0
    np.testing.assert_allclose(after[0], before[0], rtol=1e-9, atol=1e-8)
    assert after[1:] == before[1:]
    mass = np.asarray([states[i].mass for i in result.state])
    shell = result.momentum[:, 0] ** 2 - np.sum(result.momentum[:, 1:] ** 2, axis=1)
    np.testing.assert_allclose(shell, mass**2, atol=1e-8)


def test_annihilation_pions_carry_a_charge_of_three():
    # Delta++ + anti-Delta- has Q = 3; drawing two pions for it used to crash the cascade.
    rng = np.random.default_rng(4)
    pion_mass = 0.13957
    counts = [hc._annihilation_pion_count(2.5, 3, pion_mass, rng) for _ in range(4000)]
    assert min(counts) == 3 and max(counts) > 6
    for n in counts[:200]:
        charges = hc._pion_charges(3, n, rng)
        assert len(charges) == n and sum(charges) == 3
    assert hc._annihilation_pion_count(0.40, 3, pion_mass, rng) is None
    states, index = hadron_table()
    name = {k: v for v, k in index.items()}
    delta_pp = next(k for k, s in enumerate(states) if s.baryon == 1 and s.charge == 2 and s.strangeness == 0)
    anti_delta_m = next(k for k, s in enumerate(states) if s.baryon == -1 and s.charge == 1 and s.strangeness == 0)
    state, momentum, position, time = _thermal_box([name[delta_pp], name[anti_delta_m]], 400, 0.16, 3.0, rng)
    settings = hc.CascadeSettings(n_test=1, dt=0.1, t_end=0.5, cross_section_scale=3.0)
    result = hc.run_cascade(state, momentum, position, time, rng, settings, decay_remaining=False)
    assert result.annihilations > 20
    assert sum(states[i].charge for i in result.state) == sum(states[i].charge for i in state)
    np.testing.assert_allclose(result.momentum.sum(axis=0), momentum.sum(axis=0), rtol=1e-9, atol=1e-8)


def test_stochastic_collision_rate_matches_kinetic_theory():
    """dN_coll/dt = (1/2) n^2 <v_rel> sigma V for a uniform gas (per physical event, N_test test particles).

    Randomly shifted cells straddle the box faces; a pair shares a cell with probability sum_c (V_c^box/V)^2,
    which per axis is (n - 1/3)/n of the bulk value for a box n cells wide."""
    rng = np.random.default_rng(4)
    n_test, size, physical = 4, 12.0, 1500
    state, momentum, position, time = _thermal_box(["pi+"], physical * n_test, 0.15, size, rng)
    settings = hc.CascadeSettings(n_test=n_test, dt=0.1, t_end=0.3, cell_size=1.0, annihilation=False)
    result = hc.run_cascade(state, momentum, position, time, rng, settings, decay_remaining=False)
    i, j = rng.integers(0, state.size, (2, 200000))
    p1, p2 = momentum[i], momentum[j]
    dot = p1[:, 0] * p2[:, 0] - np.sum(p1[:, 1:] * p2[:, 1:], axis=1)
    m = 0.13957
    v_rel = np.sqrt(np.maximum(dot**2 - m**4, 0.0)) / (p1[:, 0] * p2[:, 0])
    sigma = 4.0 * (2.0 / 3.0) ** 2  # fm^2, AQM pi pi
    density = physical / size**3
    edge = ((size - 1.0 / 3.0) / size) ** 3  # cell_size = 1 fm
    expected = 0.5 * density**2 * v_rel.mean() * sigma * size**3 * 0.3 * n_test * edge  # all test particles
    assert abs(result.collisions / expected - 1.0) < 0.08, (result.collisions, expected)


def test_cascade_without_collisions_reproduces_cooper_frye_observables():
    """With the cross sections off, the cascade only decays the sampled primaries: its midrapidity spectra and
    flow must equal the pool averages of the Cooper-Frye sampler (checks the boost-invariant spreading in eta_s)."""
    import hic.blender_event_pipeline as bep

    args = bep.parse_args(["--cpu", "--grid-size", "64", "--extent", "12", "--particles", "1", "--candidate-pool", "200000",
                           "--impact-parameter", "8.0", "--seed", "11"])
    event = bep.simulate(args, verbose=False)
    planes = bep.participant_eccentricities(event.hydro.energy_density[0], event.axis)
    psi = {n: planes[n][1] for n in (2, 3)}
    pool = bep.sample_cooper_frye_particles(args, event.surface, np.random.default_rng(3))
    q2 = pool.flow["q2_ref"]
    pool_v2 = q2[0] * math.cos(2 * psi[2]) + q2[1] * math.sin(2 * psi[2])
    settings = hc.CascadeSettings(n_test=40, cross_section_scale=0.0)
    rng = np.random.default_rng(5)
    result = hc.run_cascade(*hc.sample_primaries(args, event.surface, rng, settings), rng, settings)
    obs = hc.observables(result, psi)
    assert abs(obs["mean_pt_pion"] / pool.mean_pt_identified[0] - 1.0) < 0.015
    assert abs(obs["mean_pt_proton"] / pool.mean_pt_identified[2] - 1.0) < 0.04
    assert abs(obs["dnch_deta"] / pool.dnch_deta - 1.0) < 0.04
    # ~1.6e4 reference hadrons with decay correlations: statistical error ~0.007.
    assert abs(obs["v2_participant_plane"] - pool_v2) < 0.02 and pool_v2 > 0.04
    assert obs["collisions_per_hadron"] == 0.0
