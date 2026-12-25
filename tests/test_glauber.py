"""Physical sanity checks of the Monte Carlo Glauber geometry used by the reference event."""
import numpy as np
import pytest

from hic.blender_event_pipeline import sample_woods_saxon_3d
from hic.nuclear_collision_2d import gaussian_overlap_opacity, tag_glauber_collisions

AU_A, AU_RADIUS, AU_SKIN, SIGMA_NN_FM2 = 197, 6.38, 0.535, 4.2  # 42 mb


def sample_event(impact_parameter: float, seed: int) -> tuple[int, int]:
    rng = np.random.default_rng(seed)
    a = sample_woods_saxon_3d(AU_A, AU_RADIUS, AU_SKIN, rng)
    b = sample_woods_saxon_3d(AU_A, AU_RADIUS, AU_SKIN, rng)
    part_a, part_b, collision_x, _ = tag_glauber_collisions(
        a[:, 0], a[:, 1], b[:, 0], b[:, 1], impact_parameter, SIGMA_NN_FM2
    )
    return int(part_a.sum() + part_b.sum()), int(collision_x.size)


def test_woods_saxon_sample_is_centered_with_expected_radius():
    nucleus = sample_woods_saxon_3d(AU_A, AU_RADIUS, AU_SKIN, np.random.default_rng(3))
    assert nucleus.shape == (AU_A, 3)
    np.testing.assert_allclose(nucleus.mean(axis=0), 0.0, atol=1.0e-5)
    rms = float(np.sqrt(np.mean(np.sum(nucleus.astype(np.float64) ** 2, axis=1))))
    # Woods-Saxon with R=6.38, a=0.535 has <r^2>^(1/2) ~ 5.3 fm; allow sampling noise.
    assert 4.9 < rms < 5.7


def test_reference_event_geometry_is_reproducible():
    # README / REPRODUCIBILITY reference: seed 17, b = 5.7 fm.
    rng = np.random.default_rng(17)
    a = sample_woods_saxon_3d(AU_A, AU_RADIUS, AU_SKIN, rng)
    b = sample_woods_saxon_3d(AU_A, AU_RADIUS, AU_SKIN, rng)
    part_a, part_b, collision_x, _ = tag_glauber_collisions(
        a[:, 0], a[:, 1], b[:, 0], b[:, 1], 5.7, SIGMA_NN_FM2
    )
    assert int(part_a.sum() + part_b.sum()) == 236
    assert int(collision_x.size) == 574


def test_central_collisions_wound_most_nucleons():
    n_part = [sample_event(0.0, seed)[0] for seed in range(5)]
    assert 360 <= np.mean(n_part) <= 2 * AU_A


@pytest.mark.parametrize("seed", range(3))
def test_participants_and_collisions_decrease_with_impact_parameter(seed):
    values = [sample_event(b, seed) for b in (0.0, 5.0, 10.0, 15.0)]
    n_part = [v[0] for v in values]
    n_coll = [v[1] for v in values]
    assert n_part == sorted(n_part, reverse=True)
    assert n_coll == sorted(n_coll, reverse=True)
    assert all(c >= p / 2 for p, c in values if p > 0)  # each participant pair implies >= 1 collision


def test_minimum_distance_separates_nucleons_and_keeps_the_radial_density():
    rng = np.random.default_rng(8)
    plain = [sample_woods_saxon_3d(AU_A, AU_RADIUS, AU_SKIN, rng) for _ in range(30)]
    spaced = [sample_woods_saxon_3d(AU_A, AU_RADIUS, AU_SKIN, rng, min_distance=1.375) for _ in range(30)]

    def close_pairs(nucleus):
        """Radii (the larger of each pair) of the pairs closer than the minimum distance."""
        d = np.linalg.norm(nucleus[:, None] - nucleus[None], axis=2)
        i, j = np.triu_indices(AU_A, 1)
        near = d[i, j] < 1.374
        radius = np.linalg.norm(nucleus, axis=1)
        return np.maximum(radius[i[near]], radius[j[near]])

    assert np.mean([close_pairs(n).size for n in plain]) > 100
    # At a fixed small radius there may be no free direction: only pairs near the centre can stay close.
    left = np.concatenate([close_pairs(n) for n in spaced])
    assert left.size <= 0.5 * len(spaced) and (left < 2.0).all()
    rms = lambda nuclei: np.sqrt(np.mean([np.sum(n**2, axis=1).mean() for n in nuclei]))
    assert rms(spaced) == pytest.approx(rms(plain), rel=0.01)


@pytest.mark.parametrize("width", [0.5, 1.19])
def test_gaussian_collision_profile_reproduces_the_inelastic_cross_section(width):
    sigma = 4.2
    opacity = gaussian_overlap_opacity(sigma, width)
    b = np.linspace(0.0, 20.0, 200001)
    probability = 1.0 - np.exp(-opacity * np.exp(-(b**2) / (4.0 * width**2)))
    assert np.sum(2.0 * np.pi * b * probability) * (b[1] - b[0]) == pytest.approx(sigma, rel=1.0e-4)
    # One nucleon on many at fixed distance: the hit fraction is the probability.
    distance, targets = 1.0, 40000
    zero, others = np.zeros(1), np.full(targets, distance)
    _, hit, _, _ = tag_glauber_collisions(zero, zero, others, np.zeros(targets), 0.0, sigma, width, np.random.default_rng(1))
    assert hit.mean() == pytest.approx(np.interp(distance, b, probability), abs=0.01)
