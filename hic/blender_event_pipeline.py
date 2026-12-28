import argparse
import json
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn.functional as torch_functional
except ModuleNotFoundError as error:
    raise SystemExit("PyTorch is required. Run .\\setup.ps1 first.") from error

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hic.eos import EquationOfState, read_eos_table
from hic import viscous_hydro
from hic.hadrons import HBARC, CLASS_NAMES, decay_all, hadron_table, hrg_thermodynamics, number_densities
from hic.glauber_ensemble import eccentricity_n
from hic.ideal_hydro_2d import (
    apply_bjorken_cooling,
    conserved_from_primitive,
    primitive_from_conserved,
    hydro_step,
)
from hic.nuclear_collision_2d import make_grid, tag_glauber_collisions


SPECIES_NAMES = np.asarray(CLASS_NAMES)  # display classes of final hadrons: pions, kaons, baryons
HBARC_GEV_FM = 0.1973269804


@dataclass
class EventGeometry:
    nucleus_a_xyz: np.ndarray
    nucleus_b_xyz: np.ndarray
    participant_a: np.ndarray
    participant_b: np.ndarray
    collision_centers: np.ndarray
    source: torch.Tensor
    n_part: int
    n_coll: int


@dataclass
class PreEquilibriumResult:
    tau: np.ndarray
    energy_density: np.ndarray
    momentum_x: np.ndarray
    momentum_y: np.ndarray
    stress_xx: np.ndarray
    stress_xy: np.ndarray
    stress_yy: np.ndarray
    landau_energy_density: np.ndarray
    effective_temperature: np.ndarray
    velocity_x: np.ndarray
    velocity_y: np.ndarray
    landau_residual: np.ndarray
    final_energy_density: torch.Tensor
    final_velocity_x: torch.Tensor
    final_velocity_y: torch.Tensor
    # (T^tt, T^tx, T^ty, T^xx, T^xy, T^yy) of the free-streamed partons at tau0 (tau^2 T^etaeta = 0).
    final_tensor: torch.Tensor | None = None


@dataclass
class HydroResult:
    tau: np.ndarray
    energy_density: np.ndarray
    temperature: np.ndarray
    velocity_x: np.ndarray
    velocity_y: np.ndarray
    max_temperature: np.ndarray
    max_velocity: np.ndarray
    total_energy_per_rapidity: np.ndarray
    eccentricity2: np.ndarray
    freezeout_tau: np.ndarray
    freezeout_velocity_x: np.ndarray
    freezeout_velocity_y: np.ndarray
    freezeout_energy: np.ndarray
    surface_elements: dict[str, np.ndarray]


@dataclass
class SurfaceResult:
    tau: np.ndarray
    x: np.ndarray
    y: np.ndarray
    velocity_x: np.ndarray
    velocity_y: np.ndarray
    d_sigma_tau: np.ndarray
    d_sigma_x: np.ndarray
    d_sigma_y: np.ndarray
    heating: np.ndarray
    shear_xx: np.ndarray | None = None  # pi^xx, pi^xy, pi^yy and Pi on the surface (viscous runs)
    shear_xy: np.ndarray | None = None
    shear_yy: np.ndarray | None = None
    bulk: np.ndarray | None = None


@dataclass
class ParticleResult:
    """Final-state hadrons of the displayed sample plus pool-based Cooper-Frye observables."""

    species: np.ndarray  # display class (index into SPECIES_NAMES)
    hadron_id: np.ndarray  # index into hadrons.hadron_table()
    parent_id: np.ndarray  # hadron emitted at the freeze-out surface (equals hadron_id if not a decay product)
    charge: np.ndarray
    mass: np.ndarray
    tau: np.ndarray
    eta_s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    energy: np.ndarray
    momentum_longitudinal: np.ndarray
    momentum_x: np.ndarray
    momentum_y: np.ndarray
    cooper_frye_weight: np.ndarray
    primaries: int  # hadrons drawn at the surface for the displayed sample
    mean_pt: float  # charged final hadrons
    v2: float  # charged final hadrons, reaction plane
    v3: float
    dn_dy: np.ndarray  # final dN/dy per display class (all charge states)
    mean_pt_identified: np.ndarray  # charged pi, K, p+pbar
    dnch_dy: float
    dnch_deta: float  # pseudorapidity density at midrapidity
    dn_dy_primaries: float
    expected_in_window: float  # primaries in |eta_s| < eta_window
    flow: dict[str, np.ndarray]  # per-event pair sums for cumulants and spectra (see flow_pair_sums)


@dataclass(frozen=True)
class NuclearShape:
    """Deformed Woods-Saxon surface, R(theta, phi) / R0 = 1 + beta2 [cos(gamma) Y20 + sqrt(2) sin(gamma) Re Y22] + beta4 Y40.

    gamma = 0 is prolate (beta2 > 0), 60 degrees oblate; a negative beta2 with gamma = 0 is oblate too.
    """

    beta2: float = 0.0
    gamma_degrees: float = 0.0
    beta4: float = 0.0

    def surface(self, directions: np.ndarray) -> np.ndarray:
        """R / R0 along unit vectors [n, 3] of the body frame."""
        x2, y2, z2 = np.moveaxis(directions * directions, -1, 0)
        gamma = math.radians(self.gamma_degrees)
        y20 = math.sqrt(5.0 / (16.0 * math.pi)) * (3.0 * z2 - 1.0)
        y22 = math.sqrt(15.0 / (16.0 * math.pi)) * (x2 - y2)  # sqrt(2) Re Y22
        y40 = 3.0 / (16.0 * math.sqrt(math.pi)) * (35.0 * z2 * z2 - 30.0 * z2 + 3.0)
        return 1.0 + self.beta2 * (math.cos(gamma) * y20 + math.sin(gamma) * y22) + self.beta4 * y40

    def largest_surface(self) -> float:
        """Upper bound of R / R0."""
        return 1.0 + math.sqrt(5.0 / (4.0 * math.pi)) * abs(self.beta2) + 3.0 / (2.0 * math.sqrt(math.pi)) * abs(self.beta4)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniformly distributed rotation matrix (from a random unit quaternion)."""
    w, x, y, z = (q := rng.normal(size=4)) / np.linalg.norm(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def sample_woods_saxon_3d(
    mass_number: int,
    radius: float,
    skin_depth: float,
    rng: np.random.Generator,
    min_distance: float = 0.0,
    shape: NuclearShape | None = None,
    shape_rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Woods-Saxon nucleon positions, recentred. ``min_distance`` > 0 keeps every pair at least that far apart.

    With ``shape`` the nucleus is deformed and randomly oriented. ``shape_rng`` supplies the random numbers that
    only a deformed nucleus needs, so ``rng`` proposes the same positions as for the spherical nucleus.
    """
    max_radius = radius + 8.0 * skin_depth
    skin = max(skin_depth, 1.0e-8)
    if shape is not None:
        shape_rng = rng if shape_rng is None else shape_rng
        rotation = random_rotation(shape_rng)  # body frame -> laboratory

        def surface(directions: np.ndarray) -> np.ndarray:
            return radius * shape.surface(directions @ rotation)
    positions: list[list[float]] = []
    while len(positions) < mass_number:
        batch = max(1024, 10 * (mass_number - len(positions)))
        xyz = rng.uniform(-max_radius, max_radius, size=(batch, 3))
        radius_values = np.linalg.norm(xyz, axis=1)
        half_density_radius = radius if shape is None else surface(xyz / np.maximum(radius_values, 1.0e-12)[:, None])
        density = 1.0 / (1.0 + np.exp((radius_values - half_density_radius) / skin))
        accepted = (radius_values <= max_radius) & (rng.random(batch) < density)
        positions.extend(xyz[accepted].tolist())
    result = np.asarray(positions[:mass_number], dtype=np.float32)
    if min_distance > 0.0:
        thinning = None
        if shape is not None:
            largest = radius * shape.largest_surface()

            def thinning(r: float, directions: np.ndarray) -> np.ndarray:
                """Keep directions in proportion to the density at radius ``r`` (relative to its upper bound)."""
                ratio = (1.0 + math.exp((r - largest) / skin)) / (1.0 + np.exp((r - surface(directions)) / skin))
                return shape_rng.random(len(directions)) < ratio
        result = separate_nucleons(result, min_distance, rng, thinning=thinning)
    result -= np.mean(result, axis=0, keepdims=True)
    return result


def separate_nucleons(positions: np.ndarray, min_distance: float, rng: np.random.Generator, tries: int = 1000,
                      thinning=None) -> np.ndarray:
    """Redraw the direction (not the radius) of the nucleons so that each keeps ``min_distance`` to those already placed.

    As in TRENTo, nucleons are placed from the smallest radius outwards, so the radial density is kept; a
    nucleon that finds no free direction after ``tries`` draws is placed anyway (rare, and only near the centre).
    ``thinning(r, directions)`` selects the directions allowed by the angular distribution of a deformed nucleus.
    """
    radii = np.sort(np.linalg.norm(positions, axis=1))
    placed = np.empty((radii.size, 3), dtype=np.float64)
    batch = 16
    for index, r in enumerate(radii):
        for _ in range(-(-tries // batch)):
            cos_theta = rng.uniform(-1.0, 1.0, batch)
            phi = rng.uniform(0.0, 2.0 * math.pi, batch)
            sin_theta = np.sqrt(1.0 - cos_theta * cos_theta)
            directions = np.column_stack((sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta))
            trial = r * directions
            separation2 = ((trial[:, None, :] - placed[None, :index, :]) ** 2).sum(axis=2)
            allowed = (separation2 >= min_distance * min_distance).all(axis=1)
            if thinning is not None:
                allowed &= thinning(r, directions)
            free = np.flatnonzero(allowed)
            if free.size:
                break
        placed[index] = trial[free[0]] if free.size else trial[0]
    return placed.astype(np.float32)


COLLISION_STREAM = 0xC011  # second seed word of the random numbers that decide Gaussian-profile collisions
SHAPE_STREAM = 0xDEF0  # second seed word of the orientations of deformed nuclei


def nuclear_shape(args: argparse.Namespace) -> NuclearShape | None:
    """Deformation chosen on the command line; None for a spherical nucleus."""
    beta2, beta4 = getattr(args, "nucleus_beta2", 0.0), getattr(args, "nucleus_beta4", 0.0)
    return NuclearShape(beta2, getattr(args, "nucleus_gamma", 0.0), beta4) if beta2 or beta4 else None


def sample_glauber_configuration(args: argparse.Namespace, seed: int, impact_parameter: float, rng: np.random.Generator):
    """Nuclei A, B and their collisions: (A xyz, B xyz, participants of A, of B, collision x, y)."""
    shape = nuclear_shape(args)
    shape_rng = None if shape is None else np.random.default_rng([seed, SHAPE_STREAM])
    nuclei = [sample_woods_saxon_3d(args.mass_number, args.radius, args.skin_depth, rng,
                                    getattr(args, "nucleon_min_distance", 0.0), shape, shape_rng) for _ in range(2)]
    gaussian = getattr(args, "collision_profile", "disc") == "gaussian"
    collisions = tag_glauber_collisions(
        nuclei[0][:, 0], nuclei[0][:, 1], nuclei[1][:, 0], nuclei[1][:, 1], impact_parameter, args.inelastic_cross_section,
        args.nucleon_width if gaussian else None, np.random.default_rng([seed, COLLISION_STREAM]) if gaussian else None)
    return (*nuclei, *collisions)


def deposit_gaussians(
    xx: torch.Tensor,
    yy: torch.Tensor,
    points_x: np.ndarray,
    points_y: np.ndarray,
    width: float,
    weights: np.ndarray | None = None,
) -> torch.Tensor:
    if points_x.size == 0:
        return torch.zeros_like(xx)
    sigma2 = max(width * width, 1.0e-8)
    normalization = 1.0 / (2.0 * math.pi * sigma2)
    result = torch.zeros_like(xx)
    for start in range(0, points_x.size, 64):
        end = min(start + 64, points_x.size)
        px = torch.as_tensor(points_x[start:end], dtype=xx.dtype, device=xx.device).view(-1, 1, 1)
        py = torch.as_tensor(points_y[start:end], dtype=yy.dtype, device=yy.device).view(-1, 1, 1)
        distance2 = (xx.unsqueeze(0) - px) ** 2 + (yy.unsqueeze(0) - py) ** 2
        gaussians = torch.exp(-distance2 / (2.0 * sigma2))
        if weights is not None:
            gaussians = gaussians * torch.as_tensor(weights[start:end], dtype=xx.dtype, device=xx.device).view(-1, 1, 1)
        result += gaussians.sum(dim=0) * normalization
    return result


FLUCTUATION_STREAM = 0x5EED  # second seed word of the fluctuation generator, independent of the nucleon positions


@dataclass
class FluctuationWeights:
    nucleus_a: np.ndarray  # one weight per nucleon of A (only participants deposit)
    nucleus_b: np.ndarray
    collisions: np.ndarray  # one weight per binary collision


def fluctuation_weights(seed: int, mass_number: int, n_coll: int, shape: float) -> FluctuationWeights | None:
    """Per-nucleon (and per-collision) multiplicity fluctuations: Gamma weights with mean 1 and variance 1/shape.

    They come from their own generator, seeded by the event seed, so the nucleon positions and the later
    particle sampling are the same as without fluctuations, and the centrality scan can reproduce them.
    The nucleon weights are drawn first so they do not depend on the number of collisions.
    """
    if shape <= 0.0:
        return None
    rng = np.random.default_rng([seed, FLUCTUATION_STREAM])
    scale = 1.0 / shape
    return FluctuationWeights(rng.gamma(shape, scale, mass_number), rng.gamma(shape, scale, mass_number),
                              rng.gamma(shape, scale, n_coll))


CONSTITUENT_STREAM = 0xC057  # second seed word of the constituent positions, independent of everything above


def participant_width(args: argparse.Namespace) -> float:
    """Gaussian width of what a participant deposits: the constituent's with --nucleon-constituents, else the nucleon's."""
    return args.constituent_width if getattr(args, "nucleon_constituents", 0) else args.nucleon_width


def split_into_constituents(
    points: tuple[np.ndarray, np.ndarray], weights: np.ndarray | None, offsets: np.ndarray
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Replace each participant by its constituents, displaced by ``offsets`` [nucleon, constituent, xy], with equal shares of its weight."""
    count = offsets.shape[1]
    shares = np.ones(offsets.shape[0]) if weights is None else np.asarray(weights, dtype=np.float64)
    positions = np.stack(points, axis=-1)[:, None, :] + offsets
    return (positions[..., 0].ravel(), positions[..., 1].ravel()), np.repeat(shares / count, count)


def participant_deposits(
    args: argparse.Namespace,
    seed: int,
    impact_parameter: float,
    nucleus_a: np.ndarray,
    nucleus_b: np.ndarray,
    participant_a: np.ndarray,
    participant_b: np.ndarray,
    n_coll: int,
):
    """Positions of the deposits of A and of B and their weights (A, B, collisions; None without any).

    The event and the centrality scan both use it, so the scan ranks the source that the event deposits.
    Nucleus A sits at -b/2 and B at +b/2 along y. With --nucleon-constituents n, every participant is split into n
    Gaussians of width v whose centres scatter around the nucleon with width sqrt(w^2 - v^2): the mean nucleon keeps
    its Gaussian profile of width w, and collisions are still decided between whole nucleons.
    """
    points_a = (nucleus_a[participant_a, 0], nucleus_a[participant_a, 1] - 0.5 * impact_parameter)
    points_b = (nucleus_b[participant_b, 0], nucleus_b[participant_b, 1] + 0.5 * impact_parameter)
    fluctuations = fluctuation_weights(seed, args.mass_number, n_coll, getattr(args, "fluctuation_k", 0.0))
    weights = None if fluctuations is None else (
        fluctuations.nucleus_a[participant_a], fluctuations.nucleus_b[participant_b], fluctuations.collisions)
    count = getattr(args, "nucleon_constituents", 0)
    if not count:
        return points_a, points_b, weights
    # Drawn for every nucleon, so that they do not depend on which nucleons collide.
    scatter = math.sqrt(args.nucleon_width**2 - args.constituent_width**2)
    offsets = scatter * np.random.default_rng([seed, CONSTITUENT_STREAM]).standard_normal((2, args.mass_number, count, 2))
    weight_a, weight_b, weight_coll = weights if weights is not None else (None, None, np.ones(n_coll))
    points_a, weight_a = split_into_constituents(points_a, weight_a, offsets[0][participant_a])
    points_b, weight_b = split_into_constituents(points_b, weight_b, offsets[1][participant_b])
    return points_a, points_b, (weight_a, weight_b, weight_coll)


def generalized_mean(thickness_a, thickness_b, p: float):
    """TRENTo reduced thickness ((T_A^p + T_B^p) / 2)^(1/p); p = 0 is the geometric mean sqrt(T_A T_B)."""
    if p == 0.0:
        return (thickness_a * thickness_b) ** 0.5
    return (0.5 * (thickness_a**p + thickness_b**p)) ** (1.0 / p)


def deposit_source(
    xx: torch.Tensor,
    yy: torch.Tensor,
    participants_a: tuple[np.ndarray, np.ndarray],
    participants_b: tuple[np.ndarray, np.ndarray],
    collisions: tuple[np.ndarray, np.ndarray],
    weights: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    args: argparse.Namespace,
) -> torch.Tensor:
    """Initial source from participant and collision positions (weights: per participant of A, of B, per collision).

    Without --reduced-thickness-p it is the two-component mix
        0.5 (1 - alpha) (T_A + T_B) + alpha T_coll,
    with T the sum of unit Gaussians of width w; with it, the participant thicknesses are combined by the
    generalized mean of order p, and the binary collisions do not enter. With --nucleon-constituents the
    participants are given as their constituents (see ``participant_deposits``) and deposit with that width.
    """
    weight_a, weight_b, weight_coll = weights if weights is not None else (None, None, None)
    thickness_a = deposit_gaussians(xx, yy, participants_a[0], participants_a[1], participant_width(args), weight_a)
    thickness_b = deposit_gaussians(xx, yy, participants_b[0], participants_b[1], participant_width(args), weight_b)
    p = getattr(args, "reduced_thickness_p", None)
    if p is not None:
        return generalized_mean(thickness_a.clamp_min(0.0), thickness_b.clamp_min(0.0), p)
    binary = deposit_gaussians(xx, yy, collisions[0], collisions[1], args.nucleon_width, weight_coll)
    return 0.5 * (1.0 - args.binary_fraction) * (thickness_a + thickness_b) + args.binary_fraction * binary


def source_integral(
    participants_a: tuple[np.ndarray, np.ndarray],
    participants_b: tuple[np.ndarray, np.ndarray],
    weights: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    n_coll: int,
    args: argparse.Namespace,
    spacing: float = 0.25,
    extent: float = 10.0,
) -> float:
    """Integral of the deposited source, the initial-entropy proxy that orders events in centrality.

    For the two-component mix the Gaussians are normalised, so it is 0.5 (1 - alpha) sum w_part + alpha sum w_coll
    (0.5 (1 - alpha) N_part + alpha N_coll without fluctuations). The generalized mean is integrated on a
    coarse grid, with the Gaussians factorised in x and y.
    """
    alpha = args.binary_fraction
    p = getattr(args, "reduced_thickness_p", None)
    if p is None:
        if weights is None:
            return 0.5 * (1.0 - alpha) * (participants_a[0].size + participants_b[0].size) + alpha * n_coll
        return 0.5 * (1.0 - alpha) * float(weights[0].sum() + weights[1].sum()) + alpha * float(weights[2].sum())
    width = participant_width(args)
    spacing = min(spacing, 0.6 * width)  # narrow constituents need a finer grid
    axis = np.arange(-extent, extent + 0.5 * spacing, spacing)
    sigma2 = max(width**2, 1.0e-8)

    def thickness(points, weight):
        gx = np.exp(-((axis[None, :] - np.asarray(points[0], dtype=float)[:, None]) ** 2) / (2.0 * sigma2))
        gy = np.exp(-((axis[None, :] - np.asarray(points[1], dtype=float)[:, None]) ** 2) / (2.0 * sigma2))
        if weight is not None:
            gy = gy * np.asarray(weight, dtype=float)[:, None]
        return gy.T @ gx / (2.0 * math.pi * sigma2)  # [y, x]

    weight_a, weight_b = (weights[0], weights[1]) if weights is not None else (None, None)
    density = generalized_mean(thickness(participants_a, weight_a), thickness(participants_b, weight_b), p)
    return float(density.sum() * spacing * spacing)


def build_event_geometry(
    args: argparse.Namespace,
    xx: torch.Tensor,
    yy: torch.Tensor,
    rng: np.random.Generator,
) -> EventGeometry:
    nucleus_a, nucleus_b, participant_a, participant_b, collision_x, collision_y = sample_glauber_configuration(
        args, args.seed, args.impact_parameter, rng)

    participants_a, participants_b, weights = participant_deposits(
        args, args.seed, args.impact_parameter, nucleus_a, nucleus_b, participant_a, participant_b, int(collision_x.size))
    source = deposit_source(xx, yy, participants_a, participants_b, (collision_x, collision_y), weights, args)
    source_max = float(torch.max(source).detach().cpu())
    if source_max <= 0.0:
        raise RuntimeError("The sampled Glauber event has no binary collisions. Change the seed or impact parameter.")
    if getattr(args, "energy_scale", None) is None:
        source = source / source_max * args.initial_peak_energy
    # With --energy-scale the source stays in its natural units (participants per fm^2); the
    # pre-equilibrium stage multiplies by the global scale, so multiplicity follows the geometry.

    collision_centers = np.column_stack((collision_x, collision_y)).astype(np.float32)
    return EventGeometry(
        nucleus_a_xyz=nucleus_a,
        nucleus_b_xyz=nucleus_b,
        participant_a=participant_a,
        participant_b=participant_b,
        collision_centers=collision_centers,
        source=source,
        n_part=int(participant_a.sum() + participant_b.sum()),
        n_coll=int(collision_x.size),
    )


def build_table_eos(path: Path) -> EquationOfState:
    energy, pressure, sound_speed2, temperature = read_eos_table(path)
    return EquationOfState(
        kind="table",
        speed_of_sound2=1.0 / 3.0,
        low_speed_of_sound2=min(sound_speed2),
        high_speed_of_sound2=max(sound_speed2),
        transition_energy=1.0,
        transition_width=0.25,
        table_energy=energy,
        table_pressure=pressure,
        table_sound_speed2=sound_speed2,
        table_temperature=temperature,
    )


def physical_temperature(eos: EquationOfState, energy_density: torch.Tensor) -> torch.Tensor:
    temperature = eos.temperature(energy_density)
    minimum_table_energy = float(eos.table_energy[0])
    maximum_table_energy = float(eos.table_energy[-1])
    maximum_table_temperature = float(eos.table_temperature[-1])
    high_energy_temperature = maximum_table_temperature * torch.pow(
        torch.clamp(energy_density / maximum_table_energy, min=1.0),
        0.25,
    )
    temperature = torch.where(energy_density > maximum_table_energy, high_energy_temperature, temperature)
    # Below the table, continue T ~ e^(1/4) to zero instead of jumping from T_min to 0, so that
    # dilute cells straddling the table edge do not produce a spurious 70 MeV discontinuity.
    minimum_table_temperature = float(eos.table_temperature[0])
    low_energy_temperature = minimum_table_temperature * torch.pow(
        torch.clamp(energy_density / minimum_table_energy, min=0.0, max=1.0), 0.25
    )
    return torch.where(energy_density >= minimum_table_energy, temperature, low_energy_temperature)


def landau_match_transverse_tensor(
    energy: torch.Tensor,
    momentum_x: torch.Tensor,
    momentum_y: torch.Tensor,
    stress_xx: torch.Tensor,
    stress_xy: torch.Tensor,
    stress_yy: torch.Tensor,
    energy_floor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Find the timelike eigenvector of T^mu_nu in the transverse plane."""
    active = energy > max(100.0 * energy_floor, 1.0e-7)
    lower_energy = torch.zeros_like(energy)
    upper_energy = torch.clamp(energy, min=energy_floor)
    for _ in range(36):
        trial_energy = 0.5 * (lower_energy + upper_energy)
        coefficient_xx = stress_xx + trial_energy
        coefficient_yy = stress_yy + trial_energy
        determinant = coefficient_xx * coefficient_yy - stress_xy.square()
        safe_determinant = torch.where(
            determinant.abs() > 1.0e-12,
            determinant,
            torch.full_like(determinant, 1.0e-12),
        )
        trial_velocity_x = (momentum_x * coefficient_yy - momentum_y * stress_xy) / safe_determinant
        trial_velocity_y = (momentum_y * coefficient_xx - momentum_x * stress_xy) / safe_determinant
        eigenvalue_error = trial_energy - (
            energy - momentum_x * trial_velocity_x - momentum_y * trial_velocity_y
        )
        upper_energy = torch.where(eigenvalue_error > 0.0, trial_energy, upper_energy)
        lower_energy = torch.where(eigenvalue_error > 0.0, lower_energy, trial_energy)

    rest_frame_energy = torch.clamp(0.5 * (lower_energy + upper_energy), min=energy_floor)
    coefficient_xx = stress_xx + rest_frame_energy
    coefficient_yy = stress_yy + rest_frame_energy
    determinant = coefficient_xx * coefficient_yy - stress_xy.square()
    safe_determinant = torch.where(
        determinant.abs() > 1.0e-12,
        determinant,
        torch.full_like(determinant, 1.0e-12),
    )
    velocity_x = (momentum_x * coefficient_yy - momentum_y * stress_xy) / safe_determinant
    velocity_y = (momentum_y * coefficient_xx - momentum_x * stress_xy) / safe_determinant

    velocity_x = torch.where(active, velocity_x, 0.0)
    velocity_y = torch.where(active, velocity_y, 0.0)
    rest_frame_energy = torch.where(active, rest_frame_energy, torch.clamp(energy, min=energy_floor))

    speed = torch.sqrt(velocity_x**2 + velocity_y**2)
    limiter = torch.clamp(0.999 / torch.clamp(speed, min=1.0e-12), max=1.0)
    velocity_x = velocity_x * limiter
    velocity_y = velocity_y * limiter
    rest_frame_energy = torch.clamp(rest_frame_energy, min=energy_floor)

    gamma = torch.rsqrt(torch.clamp(1.0 - velocity_x**2 - velocity_y**2, min=1.0e-8))
    u0 = gamma
    ux = gamma * velocity_x
    uy = gamma * velocity_y
    residual_0 = energy * u0 - momentum_x * ux - momentum_y * uy - rest_frame_energy * u0
    residual_x = momentum_x * u0 - stress_xx * ux - stress_xy * uy - rest_frame_energy * ux
    residual_y = momentum_y * u0 - stress_xy * ux - stress_yy * uy - rest_frame_energy * uy
    residual_scale = torch.clamp(torch.maximum(energy.abs(), rest_frame_energy.abs()), min=1.0e-6)
    residual = torch.sqrt(residual_0**2 + residual_x**2 + residual_y**2) / residual_scale
    residual = torch.where(active, residual, 0.0)
    return rest_frame_energy, velocity_x, velocity_y, residual


def evolve_pre_equilibrium(
    args: argparse.Namespace,
    source: torch.Tensor,
    eos: EquationOfState,
) -> PreEquilibriumResult:
    height, width = source.shape
    axis_y = torch.linspace(-1.0, 1.0, height, dtype=source.dtype, device=source.device)
    axis_x = torch.linspace(-1.0, 1.0, width, dtype=source.dtype, device=source.device)
    grid_y, grid_x = torch.meshgrid(axis_y, axis_x, indexing="ij")
    base_grid = torch.stack((grid_x, grid_y), dim=-1)

    angles = torch.arange(args.preeq_angles, dtype=source.dtype, device=source.device)
    angles = 2.0 * math.pi * angles / args.preeq_angles
    direction_x = torch.cos(angles)
    direction_y = torch.sin(angles)
    times = np.linspace(args.tau_initial, args.tau0, args.preeq_snapshots, dtype=np.float64)

    raw_energy: list[torch.Tensor] = []
    raw_momentum_x: list[torch.Tensor] = []
    raw_momentum_y: list[torch.Tensor] = []
    raw_stress_xx: list[torch.Tensor] = []
    raw_stress_xy: list[torch.Tensor] = []
    raw_stress_yy: list[torch.Tensor] = []
    source_batch = source.view(1, 1, height, width).expand(args.preeq_angles, -1, -1, -1)
    for tau in times:
        propagation_time = float(tau - args.tau_initial)
        normalized_shift = propagation_time / args.extent
        sample_grid = base_grid.unsqueeze(0).expand(args.preeq_angles, -1, -1, -1).clone()
        sample_grid[..., 0] -= normalized_shift * direction_x.view(-1, 1, 1)
        sample_grid[..., 1] -= normalized_shift * direction_y.view(-1, 1, 1)
        streams = torch_functional.grid_sample(
            source_batch,
            sample_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[:, 0]
        longitudinal_dilution = args.tau_initial / max(float(tau), args.tau_initial)
        energy = longitudinal_dilution * torch.mean(streams, dim=0)
        momentum_x = longitudinal_dilution * torch.mean(streams * direction_x.view(-1, 1, 1), dim=0)
        momentum_y = longitudinal_dilution * torch.mean(streams * direction_y.view(-1, 1, 1), dim=0)
        stress_xx = longitudinal_dilution * torch.mean(streams * direction_x.square().view(-1, 1, 1), dim=0)
        stress_xy = longitudinal_dilution * torch.mean(
            streams * (direction_x * direction_y).view(-1, 1, 1), dim=0
        )
        stress_yy = longitudinal_dilution * torch.mean(streams * direction_y.square().view(-1, 1, 1), dim=0)
        raw_energy.append(energy)
        raw_momentum_x.append(momentum_x)
        raw_momentum_y.append(momentum_y)
        raw_stress_xx.append(stress_xx)
        raw_stress_xy.append(stress_xy)
        raw_stress_yy.append(stress_yy)

    raw_matched_energy, _, _, _ = landau_match_transverse_tensor(
        raw_energy[-1],
        raw_momentum_x[-1],
        raw_momentum_y[-1],
        raw_stress_xx[-1],
        raw_stress_xy[-1],
        raw_stress_yy[-1],
        args.energy_floor,
    )
    if getattr(args, "energy_scale", None) is None:
        # Event-by-event normalization: the Landau-frame peak at tau0 equals --initial-peak-energy.
        scale = args.initial_peak_energy / max(float(torch.max(raw_matched_energy).detach().cpu()), 1.0e-12)
    else:
        # Global normalization: e(tau0) = energy_scale x (Landau-matched free-streamed source), the same
        # constant for every event, as needed to compare centralities.
        scale = float(args.energy_scale)

    energy_frames: list[np.ndarray] = []
    momentum_x_frames: list[np.ndarray] = []
    momentum_y_frames: list[np.ndarray] = []
    stress_xx_frames: list[np.ndarray] = []
    stress_xy_frames: list[np.ndarray] = []
    stress_yy_frames: list[np.ndarray] = []
    landau_energy_frames: list[np.ndarray] = []
    effective_temperature_frames: list[np.ndarray] = []
    velocity_x_frames: list[np.ndarray] = []
    velocity_y_frames: list[np.ndarray] = []
    residual_frames: list[np.ndarray] = []
    final_energy_density = torch.empty_like(source)
    final_velocity_x = torch.empty_like(source)
    final_velocity_y = torch.empty_like(source)
    tensor_frames = zip(
        raw_energy,
        raw_momentum_x,
        raw_momentum_y,
        raw_stress_xx,
        raw_stress_xy,
        raw_stress_yy,
    )
    for index, (energy, momentum_x, momentum_y, stress_xx, stress_xy, stress_yy) in enumerate(tensor_frames):
        scaled_energy = energy * scale
        scaled_momentum_x = momentum_x * scale
        scaled_momentum_y = momentum_y * scale
        scaled_stress_xx = stress_xx * scale
        scaled_stress_xy = stress_xy * scale
        scaled_stress_yy = stress_yy * scale
        matched_energy, velocity_x, velocity_y, residual = landau_match_transverse_tensor(
            scaled_energy,
            scaled_momentum_x,
            scaled_momentum_y,
            scaled_stress_xx,
            scaled_stress_xy,
            scaled_stress_yy,
            args.energy_floor,
        )
        effective_temperature = physical_temperature(eos, matched_energy)
        energy_frames.append(scaled_energy.detach().cpu().numpy().astype(np.float32))
        momentum_x_frames.append(scaled_momentum_x.detach().cpu().numpy().astype(np.float32))
        momentum_y_frames.append(scaled_momentum_y.detach().cpu().numpy().astype(np.float32))
        stress_xx_frames.append(scaled_stress_xx.detach().cpu().numpy().astype(np.float32))
        stress_xy_frames.append(scaled_stress_xy.detach().cpu().numpy().astype(np.float32))
        stress_yy_frames.append(scaled_stress_yy.detach().cpu().numpy().astype(np.float32))
        landau_energy_frames.append(matched_energy.detach().cpu().numpy().astype(np.float32))
        effective_temperature_frames.append(effective_temperature.detach().cpu().numpy().astype(np.float32))
        velocity_x_frames.append(velocity_x.detach().cpu().numpy().astype(np.float32))
        velocity_y_frames.append(velocity_y.detach().cpu().numpy().astype(np.float32))
        residual_frames.append(residual.detach().cpu().numpy().astype(np.float32))
        if index == len(raw_energy) - 1:
            final_energy_density = matched_energy
            final_velocity_x = velocity_x
            final_velocity_y = velocity_y
            final_tensor = torch.stack((scaled_energy, scaled_momentum_x, scaled_momentum_y,
                                        scaled_stress_xx, scaled_stress_xy, scaled_stress_yy))

    print(
        f"Pre-equilibrium: tau={times[0]:.3f}->{times[-1]:.3f} fm/c, "
        f"angles={args.preeq_angles}, max preflow="
        f"{float(torch.max(torch.sqrt(final_velocity_x**2 + final_velocity_y**2)).detach().cpu()):.3f}c"
    )
    return PreEquilibriumResult(
        tau=times.astype(np.float32),
        energy_density=np.asarray(energy_frames, dtype=np.float32),
        momentum_x=np.asarray(momentum_x_frames, dtype=np.float32),
        momentum_y=np.asarray(momentum_y_frames, dtype=np.float32),
        stress_xx=np.asarray(stress_xx_frames, dtype=np.float32),
        stress_xy=np.asarray(stress_xy_frames, dtype=np.float32),
        stress_yy=np.asarray(stress_yy_frames, dtype=np.float32),
        landau_energy_density=np.asarray(landau_energy_frames, dtype=np.float32),
        effective_temperature=np.asarray(effective_temperature_frames, dtype=np.float32),
        velocity_x=np.asarray(velocity_x_frames, dtype=np.float32),
        velocity_y=np.asarray(velocity_y_frames, dtype=np.float32),
        landau_residual=np.asarray(residual_frames, dtype=np.float32),
        final_energy_density=final_energy_density,
        final_velocity_x=final_velocity_x,
        final_velocity_y=final_velocity_y,
        final_tensor=final_tensor,
    )


def isotherm_crossings(
    previous_temperature: torch.Tensor,
    temperature: torch.Tensor,
    threshold: float,
    previous_tau: float,
    dt: float,
    dx: float,
    previous_velocity: tuple[torch.Tensor, torch.Tensor],
    velocity: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Surface elements where the isotherm T = threshold crosses a cell during one time step.

    Both cooling (T falls through the threshold) and heating crossings are kept. Each element is
    the piece of the hypersurface F = T - threshold = 0 above one cell, so its projection on the
    transverse plane is dx^2 and its covariant normal, oriented toward the cold side, is

        dsigma_mu = -tau dx^2 (d_mu T) / |d_tau T|,   mu = (tau, x, y), per unit space-time rapidity.

    For a single cooling crossing this equals the familiar tau dx^2 (1, -d_x tau_f, -d_y tau_f).
    Heating crossings come from the expanding edge of the fireball; their Cooper-Frye flux is
    positive only for hadrons that outrun the moving isotherm.
    """
    previous_hot = previous_temperature >= threshold
    hot = temperature >= threshold
    crossed = previous_hot != hot
    if not bool(torch.any(crossed)):
        return {}
    difference = temperature - previous_temperature
    fraction = torch.clamp((threshold - previous_temperature) / torch.where(crossed, difference, 1.0), 0.0, 1.0)
    d_tau_temperature = difference / dt
    grad_previous_y, grad_previous_x = torch.gradient(previous_temperature, spacing=dx)
    grad_y, grad_x = torch.gradient(temperature, spacing=dx)
    grad_x = grad_previous_x + fraction * (grad_x - grad_previous_x)
    grad_y = grad_previous_y + fraction * (grad_y - grad_previous_y)
    tau = previous_tau + fraction * dt
    scale = -tau * dx * dx / torch.abs(d_tau_temperature).clamp(min=1.0e-30)
    velocity_x = previous_velocity[0] + fraction * (velocity[0] - previous_velocity[0])
    velocity_y = previous_velocity[1] + fraction * (velocity[1] - previous_velocity[1])
    rows, columns = torch.nonzero(crossed, as_tuple=True)
    return {
        "row": rows,
        "column": columns,
        "tau": tau[crossed],
        "velocity_x": velocity_x[crossed],
        "velocity_y": velocity_y[crossed],
        "d_sigma_tau": (scale * d_tau_temperature)[crossed],
        "d_sigma_x": (scale * grad_x)[crossed],
        "d_sigma_y": (scale * grad_y)[crossed],
        "heating": (~previous_hot)[crossed],
    }


# Corners of a (tau, y, x) cube: index = 4 * time_bit + 2 * y_bit + x_bit.
_CUBE_CORNERS = [(t, y, x) for t in (0, 1) for y in (0, 1) for x in (0, 1)]
_CUBE_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


def _face_hot_fraction(
    corners: torch.Tensor, threshold: float, samples: int = 16, first_axis_weight: tuple[float, float] | None = None
) -> torch.Tensor:
    """Hot (>= threshold) fraction of a face from its bilinear interpolant; corners (M, 2, 2) in face coordinates.

    With ``first_axis_weight`` = (w0, w1) the fraction is weighted by a factor varying linearly from w0 to w1
    along the first face coordinate (tau on the side faces, where the Milne measure is tau) and normalized
    by its mean, so that ``fraction * mean weight * area`` is the weighted hot area.
    """
    s = (torch.arange(samples, dtype=corners.dtype, device=corners.device) + 0.5) / samples
    u = s.view(1, -1, 1)
    w = s.view(1, 1, -1)
    c = corners.view(-1, 2, 2, 1, 1)
    value = (
        (1 - u) * (1 - w) * c[:, 0, 0] + (1 - u) * w * c[:, 0, 1]
        + u * (1 - w) * c[:, 1, 0] + u * w * c[:, 1, 1]
    )
    hot = (value >= threshold).to(corners.dtype)
    if first_axis_weight is not None:
        w0, w1 = first_axis_weight
        weight = (w0 + (w1 - w0) * u) / (0.5 * (w0 + w1))
        hot = hot * weight
    return hot.mean(dim=(1, 2))


def _cube_hot_fraction(cube: torch.Tensor, threshold: float, samples: int = 8) -> torch.Tensor:
    """Hot fraction of a cube's volume from its trilinear interpolant; cube (M, 2, 2, 2) in (t, y, x)."""
    s = (torch.arange(samples, dtype=cube.dtype, device=cube.device) + 0.5) / samples
    a = s.view(1, -1, 1, 1)
    b = s.view(1, 1, -1, 1)
    c = s.view(1, 1, 1, -1)
    value = torch.zeros((cube.shape[0], samples, samples, samples), dtype=cube.dtype, device=cube.device)
    for t in (0, 1):
        for y in (0, 1):
            for x in (0, 1):
                weight = (a if t else 1 - a) * (b if y else 1 - b) * (c if x else 1 - c)
                value = value + weight * cube[:, t, y, x].view(-1, 1, 1, 1)
    return (value >= threshold).to(cube.dtype).mean(dim=(1, 2, 3))


def isotherm_cubes(
    previous_temperature: torch.Tensor,
    temperature: torch.Tensor,
    threshold: float,
    previous_tau: float,
    dt: float,
    dx: float,
    previous_velocity: tuple[torch.Tensor, torch.Tensor],
    velocity: tuple[torch.Tensor, torch.Tensor],
    extra_fields: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor]:
    """Isotherm surface elements of the (tau, x, y) cubes between two time steps.

    Corners are cell centres at tau and tau + dt. In each cube the hot region H (T >= threshold, from the
    multilinear interpolant) is bounded by the isotherm S and by the hot parts of the cube's six faces.
    The closed boundary of H has zero total vector area, so the covariant normal of S, oriented toward
    the cold side, is

        dsigma_mu(S) = - sum_faces (hot fraction) * (face area) * (outward face normal)_mu + delta_mu^tau V_hot,

    where the last term (the hot coordinate volume) appears because the Milne measure tau varies across
    the cube. Face areas are tau dx^2 (tau faces) and tau_mid dt dx (x and y faces). Neighbouring cubes share
    faces and their hot fractions, so the surface closes exactly and its total flux telescopes: folds and
    flickering crossings inside a cell no longer add spurious area. The fluid velocity, position and time
    of the element are averages over the points where the isotherm cuts the cube's edges.
    """
    t0, t1 = previous_temperature, temperature
    corner_values = torch.stack([
        (t0 if t == 0 else t1)[y: y + t0.shape[0] - 1, x: x + t0.shape[1] - 1] for t, y, x in _CUBE_CORNERS
    ])  # (8, ny - 1, nx - 1)
    hot = corner_values >= threshold
    mixed = hot.any(dim=0) & ~hot.all(dim=0)
    if not bool(torch.any(mixed)):
        return {}
    rows, columns = torch.nonzero(mixed, as_tuple=True)
    temps = corner_values[:, rows, columns].T  # (M, 8)

    def corners_of(field_previous: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            (field_previous if t == 0 else field)[rows + y, columns + x] for t, y, x in _CUBE_CORNERS
        ], dim=1)

    vx = corners_of(previous_velocity[0], velocity[0])
    vy = corners_of(previous_velocity[1], velocity[1])
    extras = {name: corners_of(before, after) for name, (before, after) in (extra_fields or {}).items()}
    cube = temps.view(-1, 2, 2, 2)  # (M, t, y, x)
    tau_next = previous_tau + dt
    tau_mid = previous_tau + 0.5 * dt
    frac_bottom = _face_hot_fraction(cube[:, 0], threshold)
    frac_top = _face_hot_fraction(cube[:, 1], threshold)
    tau_weight = (previous_tau, tau_next)  # side faces: Milne measure tau varies along their tau edge
    frac_x_left = _face_hot_fraction(cube[:, :, :, 0], threshold, first_axis_weight=tau_weight)
    frac_x_right = _face_hot_fraction(cube[:, :, :, 1], threshold, first_axis_weight=tau_weight)
    frac_y_low = _face_hot_fraction(cube[:, :, 0, :], threshold, first_axis_weight=tau_weight)
    frac_y_high = _face_hot_fraction(cube[:, :, 1, :], threshold, first_axis_weight=tau_weight)
    # Milne measure: the closed boundary of H has vector area int_H d_mu(tau) dV, not zero, which adds the
    # hot volume to the tau component.
    hot_volume = _cube_hot_fraction(cube, threshold) * dt * dx * dx
    d_sigma_tau = -(frac_top * tau_next - frac_bottom * previous_tau) * dx * dx + hot_volume
    d_sigma_x = -(frac_x_right - frac_x_left) * tau_mid * dt * dx
    d_sigma_y = -(frac_y_high - frac_y_low) * tau_mid * dt * dx

    # Edge crossings: linear interpolation of position, time and velocity where T = threshold.
    sums = {key: torch.zeros(rows.numel(), dtype=temps.dtype, device=temps.device)
            for key in ("t", "y", "x", "vx", "vy", "n", *extras)}
    for a, b in _CUBE_EDGES:
        ta, tb = temps[:, a], temps[:, b]
        crosses = (ta >= threshold) != (tb >= threshold)
        f = torch.where(crosses, (threshold - ta) / torch.where(crosses, tb - ta, torch.ones_like(ta)), torch.zeros_like(ta))
        f = torch.clamp(f, 0.0, 1.0) * crosses
        for axis, key in enumerate(("t", "y", "x")):
            sums[key] += crosses * (_CUBE_CORNERS[a][axis] + f * (_CUBE_CORNERS[b][axis] - _CUBE_CORNERS[a][axis]))
        sums["vx"] += crosses * (vx[:, a] + f * (vx[:, b] - vx[:, a]))
        sums["vy"] += crosses * (vy[:, a] + f * (vy[:, b] - vy[:, a]))
        for name, corners in extras.items():
            sums[name] += crosses * (corners[:, a] + f * (corners[:, b] - corners[:, a]))
        sums["n"] += crosses
    count = torch.clamp(sums["n"], min=1.0)
    return {
        "row": rows,
        "column": columns,
        "x_offset": sums["x"] / count,
        "y_offset": sums["y"] / count,
        "tau": previous_tau + dt * sums["t"] / count,
        "velocity_x": sums["vx"] / count,
        "velocity_y": sums["vy"] / count,
        "d_sigma_tau": d_sigma_tau,
        "d_sigma_x": d_sigma_x,
        "d_sigma_y": d_sigma_y,
        "heating": d_sigma_tau < 0.0,
        **{name: sums[name] / count for name in extras},
    }


def viscous_parameters(args: argparse.Namespace) -> viscous_hydro.ViscousParameters:
    return viscous_hydro.ViscousParameters(
        eta_over_s=getattr(args, "eta_over_s", 0.0),
        eta_over_s_slope=getattr(args, "eta_over_s_slope", 0.0),
        zeta_over_s_max=getattr(args, "zeta_over_s_max", 0.0),
        zeta_peak_temperature=getattr(args, "zeta_peak_temperature", 0.165),
        zeta_width=getattr(args, "zeta_width", 0.03),
        eta_kink_temperature=getattr(args, "eta_kink_temperature", 0.154),
        eta_over_s_low_slope=getattr(args, "eta_over_s_low_slope", 0.0),
        zeta_skewness=getattr(args, "zeta_skewness", 0.0),
        shear_relaxation=getattr(args, "shear_relaxation", 5.0),
        second_order=getattr(args, "second_order", "basic"),
    )


def evolve_hydrodynamics(
    args: argparse.Namespace,
    preequilibrium: PreEquilibriumResult,
    eos: EquationOfState,
    xx: torch.Tensor,
    yy: torch.Tensor,
    dx: float,
) -> HydroResult:
    params = viscous_parameters(args)
    temperature_of = lambda energy: physical_temperature(eos, energy)  # noqa: E731
    viscous_state = None
    if params.active:
        viscous_state = viscous_hydro.initial_state(
            torch.clamp(preequilibrium.final_energy_density, min=args.energy_floor),
            preequilibrium.final_velocity_x,
            preequilibrium.final_velocity_y,
            eos, params, temperature_of, args.tau0, dx, initial_shear=args.initial_shear,
            stress_tensor=preequilibrium.final_tensor,
        )
        state = viscous_state.conserved
    else:
        state = conserved_from_primitive(
            torch.clamp(preequilibrium.final_energy_density, min=args.energy_floor),
            preequilibrium.final_velocity_x,
            preequilibrium.final_velocity_y,
            eos,
        )
    base_dt = args.cfl * dx
    tau = args.tau0
    next_snapshot_tau = tau

    freezeout_tau = torch.full_like(preequilibrium.final_energy_density, float("nan"))
    freezeout_velocity_x = torch.zeros_like(preequilibrium.final_energy_density)
    freezeout_velocity_y = torch.zeros_like(preequilibrium.final_energy_density)
    freezeout_energy = torch.zeros_like(preequilibrium.final_energy_density)

    if viscous_state is not None:
        previous_energy = viscous_state.primitive["e"]
        previous_vx, previous_vy = viscous_state.primitive["vx"], viscous_state.primitive["vy"]
        previous_stress = (*viscous_state.shear, viscous_state.bulk)
    else:
        previous_energy, _, previous_vx, previous_vy = primitive_from_conserved(
            state[0], state[1], state[2], eos, args.energy_floor
        )
        previous_stress = None
    previous_temperature = physical_temperature(eos, previous_energy)
    element_chunks: list[dict[str, torch.Tensor]] = []

    tau_frames: list[float] = []
    energy_frames: list[np.ndarray] = []
    temperature_frames: list[np.ndarray] = []
    vx_frames: list[np.ndarray] = []
    vy_frames: list[np.ndarray] = []
    max_temperature_values: list[float] = []
    max_velocity_values: list[float] = []
    total_energy_values: list[float] = []
    eccentricity_values: list[float] = []

    def append_snapshot(
        snapshot_tau: float,
        energy_density: torch.Tensor,
        velocity_x: torch.Tensor,
        velocity_y: torch.Tensor,
        temperature: torch.Tensor,
    ) -> None:
        if tau_frames and abs(tau_frames[-1] - snapshot_tau) < 1.0e-7:
            return
        speed = torch.sqrt(velocity_x * velocity_x + velocity_y * velocity_y)
        tau_frames.append(snapshot_tau)
        energy_frames.append(energy_density.detach().cpu().numpy().astype(np.float32))
        temperature_frames.append(temperature.detach().cpu().numpy().astype(np.float32))
        vx_frames.append(velocity_x.detach().cpu().numpy().astype(np.float32))
        vy_frames.append(velocity_y.detach().cpu().numpy().astype(np.float32))
        max_temperature_values.append(float(torch.max(temperature).detach().cpu()))
        max_velocity_values.append(float(torch.max(speed).detach().cpu()))
        total_energy_values.append(float(snapshot_tau * torch.sum(state[0]).detach().cpu() * dx * dx))
        eccentricity_values.append(eccentricity_n(energy_density, xx, yy, 2))

    append_snapshot(tau, previous_energy, previous_vx, previous_vy, previous_temperature)
    next_snapshot_tau += args.snapshot_dt
    steps = 0

    while tau < args.tau_max:
        dt = min(base_dt, args.tau_max - tau)
        previous_tau = tau
        if viscous_state is not None:
            viscous_state = viscous_hydro.viscous_step(
                viscous_state, tau, dt, dx, eos, params, temperature_of, args.energy_floor
            )
            state = viscous_state.conserved
            prim = viscous_hydro.recover_primitive(viscous_state, eos, args.energy_floor)
            energy_density, velocity_x, velocity_y = prim["e"], prim["vx"], prim["vy"]
            stress = (*viscous_state.shear, viscous_state.bulk)
        else:
            state = hydro_step(state, tau, dt, dx, eos, args.energy_floor, solver=args.solver)
            energy_density, _, velocity_x, velocity_y = primitive_from_conserved(
                state[0], state[1], state[2], eos, args.energy_floor
            )
            stress = None
        tau += dt
        steps += 1
        temperature = physical_temperature(eos, energy_density)

        chunk = isotherm_cubes(
            previous_temperature,
            temperature,
            args.freezeout_temperature,
            previous_tau,
            dt,
            dx,
            (previous_vx, previous_vy),
            (velocity_x, velocity_y),
            extra_fields=(
                {name: (before, after) for name, before, after in
                 zip(("shear_xx", "shear_xy", "shear_yy", "bulk"), previous_stress, stress)}
                if stress is not None else None
            ),
        )
        if chunk:
            element_chunks.append(chunk)
        # Per-cell maps keep the last cooling crossing (cache/visualization diagnostics).
        crossed = (previous_temperature >= args.freezeout_temperature) & (
            temperature < args.freezeout_temperature
        )
        denominator = torch.clamp(previous_temperature - temperature, min=1.0e-12)
        fraction = torch.clamp((previous_temperature - args.freezeout_temperature) / denominator, 0.0, 1.0)
        interpolated_tau = previous_tau + fraction * dt
        freezeout_tau = torch.where(crossed, interpolated_tau, freezeout_tau)
        freezeout_velocity_x = torch.where(
            crossed,
            previous_vx + fraction * (velocity_x - previous_vx),
            freezeout_velocity_x,
        )
        freezeout_velocity_y = torch.where(
            crossed,
            previous_vy + fraction * (velocity_y - previous_vy),
            freezeout_velocity_y,
        )
        freezeout_energy = torch.where(
            crossed,
            previous_energy + fraction * (energy_density - previous_energy),
            freezeout_energy,
        )

        if tau + 1.0e-8 >= next_snapshot_tau:
            append_snapshot(tau, energy_density, velocity_x, velocity_y, temperature)
            while next_snapshot_tau <= tau + 1.0e-8:
                next_snapshot_tau += args.snapshot_dt

        previous_energy = energy_density
        previous_temperature = temperature
        previous_vx = velocity_x
        previous_vy = velocity_y
        previous_stress = stress

        if tau > args.tau0 + 0.5 and float(torch.max(temperature).detach().cpu()) < args.freezeout_temperature:
            append_snapshot(tau, energy_density, velocity_x, velocity_y, temperature)
            break

    print(
        f"Hydro: steps={steps}, snapshots={len(tau_frames)}, "
        f"tau={tau_frames[0]:.3f}->{tau_frames[-1]:.3f} fm/c"
    )
    element_keys = (
        "row", "column", "x_offset", "y_offset", "tau", "velocity_x", "velocity_y",
        "d_sigma_tau", "d_sigma_x", "d_sigma_y", "heating",
    ) + (("shear_xx", "shear_xy", "shear_yy", "bulk") if params.active else ())
    surface_elements = {
        key: (
            torch.cat([chunk[key] for chunk in element_chunks]).detach().cpu().numpy()
            if element_chunks
            else np.zeros(0)
        )
        for key in element_keys
    }
    return HydroResult(
        tau=np.asarray(tau_frames, dtype=np.float32),
        energy_density=np.asarray(energy_frames, dtype=np.float32),
        temperature=np.asarray(temperature_frames, dtype=np.float32),
        velocity_x=np.asarray(vx_frames, dtype=np.float32),
        velocity_y=np.asarray(vy_frames, dtype=np.float32),
        max_temperature=np.asarray(max_temperature_values, dtype=np.float32),
        max_velocity=np.asarray(max_velocity_values, dtype=np.float32),
        total_energy_per_rapidity=np.asarray(total_energy_values, dtype=np.float32),
        eccentricity2=np.asarray(eccentricity_values, dtype=np.float32),
        freezeout_tau=freezeout_tau.detach().cpu().numpy().astype(np.float32),
        freezeout_velocity_x=freezeout_velocity_x.detach().cpu().numpy().astype(np.float32),
        freezeout_velocity_y=freezeout_velocity_y.detach().cpu().numpy().astype(np.float32),
        freezeout_energy=freezeout_energy.detach().cpu().numpy().astype(np.float32),
        surface_elements=surface_elements,
    )


def build_freezeout_surface(hydro: HydroResult, axis: np.ndarray, dx: float) -> SurfaceResult:
    """Collect the isotherm-crossing elements recorded during the hydro evolution."""
    elements = hydro.surface_elements
    if elements["tau"].size == 0:
        raise RuntimeError("No cells crossed the requested freeze-out temperature.")
    rows = elements["row"].astype(np.int64)
    columns = elements["column"].astype(np.int64)
    x = axis[columns] + elements.get("x_offset", np.zeros(columns.size)) * dx
    y = axis[rows] + elements.get("y_offset", np.zeros(rows.size)) * dx
    return SurfaceResult(
        tau=elements["tau"].astype(np.float32),
        x=x.astype(np.float32),
        y=y.astype(np.float32),
        velocity_x=elements["velocity_x"].astype(np.float32),
        velocity_y=elements["velocity_y"].astype(np.float32),
        d_sigma_tau=elements["d_sigma_tau"].astype(np.float32),
        d_sigma_x=elements["d_sigma_x"].astype(np.float32),
        d_sigma_y=elements["d_sigma_y"].astype(np.float32),
        heating=elements["heating"].astype(bool),
        **{name: elements[name].astype(np.float64) for name in ("shear_xx", "shear_xy", "shear_yy", "bulk") if name in elements},
    )


def sample_thermal_magnitudes(
    masses: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
    grid_points: int = 4096,
) -> np.ndarray:
    """Rest-frame momentum magnitudes from p^2 exp(-E/T), by inverse transform of a tabulated CDF.

    A tabulated CDF per mass keeps the cost independent of m/T (rejection from a massless proposal
    accepts only ~exp(-m/T) of the trials, ~1e-5 for the heaviest resonances).
    """
    result = np.empty(masses.size, dtype=np.float64)
    for mass in np.unique(masses):
        target = np.flatnonzero(masses == mass)
        p_max = 30.0 * temperature + 6.0 * math.sqrt(max(mass * temperature, 1.0e-12))
        momentum = np.linspace(0.0, p_max, grid_points)
        density = momentum**2 * np.exp(-(np.sqrt(momentum**2 + mass**2) - mass) / temperature)
        cdf = np.concatenate(([0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(momentum))))
        cdf /= cdf[-1]
        result[target] = np.interp(rng.random(target.size), cdf, momentum)
    return result


def lorentz_boost(
    rest_energy: np.ndarray,
    rest_momentum: np.ndarray,
    beta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    beta2 = np.sum(beta * beta, axis=1)
    too_fast = beta2 >= 0.998**2
    if np.any(too_fast):
        beta[too_fast] *= (0.998 / np.sqrt(beta2[too_fast]))[:, None]
        beta2 = np.sum(beta * beta, axis=1)
    gamma = 1.0 / np.sqrt(np.maximum(1.0 - beta2, 1.0e-12))
    beta_dot_p = np.sum(beta * rest_momentum, axis=1)
    factor = np.zeros_like(beta2)
    moving = beta2 > 1.0e-14
    factor[moving] = (gamma[moving] - 1.0) * beta_dot_p[moving] / beta2[moving] + gamma[moving] * rest_energy[moving]
    lab_momentum = rest_momentum + factor[:, None] * beta
    lab_energy = gamma * (rest_energy + beta_dot_p)
    return lab_energy, lab_momentum


FLOW_HARMONICS = (2, 3)
FLOW_PT_EDGES = np.asarray((0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0))
REFERENCE_PT_RANGE = (0.2, 3.0)


def grouped_sum(values: np.ndarray, group: np.ndarray, groups: int) -> np.ndarray:
    if np.iscomplexobj(values):
        return np.bincount(group, values.real, groups) + 1j * np.bincount(group, values.imag, groups)
    return np.bincount(group, values, groups)


def pair_sum(
    weight: np.ndarray,
    phase: np.ndarray,
    parent: np.ndarray,
    groups: int,
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[float, float]:
    """Sum over pairs (i in first, j in second) of w_i w_j exp(i n (phi_i - phi_j)), real part, and of w_i w_j,
    excluding every pair whose members share a parent hadron (self-pairs and decay siblings).

    Candidates in the Cooper-Frye pool are independent, so removing same-parent pairs leaves an
    unbiased two-particle correlation of the underlying single-particle distribution.
    """
    q_first = weight[first] * phase[first]
    q_second = weight[second] * phase[second]
    q_total = q_first.sum() * np.conj(q_second.sum())
    same = grouped_sum(q_first, parent[first], groups) * np.conj(grouped_sum(q_second, parent[second], groups))
    w_total = weight[first].sum() * weight[second].sum()
    w_same = grouped_sum(weight[first], parent[first], groups) * grouped_sum(weight[second], parent[second], groups)
    return float((q_total - same.sum()).real), float(w_total - w_same.sum())


def flow_pair_sums(
    weight: np.ndarray,
    pt: np.ndarray,
    phi: np.ndarray,
    charged: np.ndarray,
    final_class: np.ndarray,
    parent: np.ndarray,
    groups: int,
) -> dict[str, np.ndarray]:
    """Per-event ingredients of v_n{2}, v_n{2}(pT) (scalar product with the reference flow) and spectra.

    ``final_class`` selects the identified hadrons: 0 pi+-, 1 K+-, 2 p and pbar (see identified_species).

    Weights must be in multiplicity units (dN per pool entry), so that summing over events weights
    each event by its number of pairs, as in a measurement.
    """
    reference = charged & (pt >= REFERENCE_PT_RANGE[0]) & (pt < REFERENCE_PT_RANGE[1])
    bins = np.digitize(pt, FLOW_PT_EDGES) - 1
    nbins = FLOW_PT_EDGES.size - 1
    out: dict[str, np.ndarray] = {"pt_edges": FLOW_PT_EDGES}
    for n in FLOW_HARMONICS:
        phase = np.exp(1j * n * phi)
        num, den = pair_sum(weight, phase, parent, groups, reference, reference)
        out[f"v{n}_ref_num"], out[f"v{n}_ref_den"] = np.asarray(num), np.asarray(den)
        q = np.sum(weight[reference] * phase[reference])
        out[f"q{n}_ref"] = np.asarray([q.real, q.imag]) / max(float(weight[reference].sum()), 1.0e-300)
        for label, selection in (("charged", charged), ("pion", charged & (final_class == 0)),
                                 ("kaon", charged & (final_class == 1)), ("proton", charged & (final_class == 2))):
            if n != 2 and label != "charged":
                continue
            nums, dens = np.zeros(nbins), np.zeros(nbins)
            for b in range(nbins):
                chosen = selection & (bins == b)
                nums[b], dens[b] = pair_sum(weight, phase, parent, groups, chosen, reference)
            out[f"v{n}_{label}_pt_num"], out[f"v{n}_{label}_pt_den"] = nums, dens
    for label, selection in (("charged", charged), ("pion", charged & (final_class == 0)),
                             ("kaon", charged & (final_class == 1)), ("proton", charged & (final_class == 2))):
        out[f"dn_dy_{label}_pt"] = np.asarray(
            [float(weight[selection & (bins == b)].sum()) for b in range(nbins)]
        )
    return out


def shear_delta_f_factor(
    args: argparse.Namespace,
    surface: SurfaceResult,
    cell: np.ndarray,
    eta_s: np.ndarray,
    lab_energy: np.ndarray,
    lab_momentum: np.ndarray,
) -> np.ndarray:
    """1 + delta f_shear / f_0, clipped >= 0 (see shear_delta_f)."""
    return np.clip(1.0 + shear_delta_f(args, surface, cell, eta_s, lab_energy, lab_momentum), 0.0, None)


def shear_delta_f(
    args: argparse.Namespace,
    surface: SurfaceResult,
    cell: np.ndarray,
    eta_s: np.ndarray,
    lab_energy: np.ndarray,
    lab_momentum: np.ndarray,
) -> np.ndarray:
    """delta f_shear / f_0 = p^mu p^nu pi_mu_nu / (2 T^2 (e + p)) (Grad 14-moment, Boltzmann).

    Evaluated in the frame boosted by eta_s along z (where the element's fluid has no longitudinal
    velocity): p'^0 = cosh(eta_s) E - sinh(eta_s) p_z, p'^z = cosh(eta_s) p_z - sinh(eta_s) E. pi^{tau mu}
    follows from orthogonality and pi^zz = tau^2 pi^etaeta from tracelessness.
    """
    from hic.lattice_eos import thermodynamics

    temperature = args.freezeout_temperature
    thermo = thermodynamics(temperature)
    enthalpy = thermo["energy_density"] + thermo["pressure"]  # GeV/fm^3
    vx, vy = surface.velocity_x[cell].astype(np.float64), surface.velocity_y[cell].astype(np.float64)
    pxx, pxy, pyy = surface.shear_xx[cell], surface.shear_xy[cell], surface.shear_yy[cell]
    ptx = vx * pxx + vy * pxy
    pty = vx * pxy + vy * pyy
    ptt = vx * ptx + vy * pty
    pzz = ptt - pxx - pyy
    cosh, sinh = np.cosh(eta_s), np.sinh(eta_s)
    pz_lab, px, py = lab_momentum[:, 0], lab_momentum[:, 1], lab_momentum[:, 2]
    p0 = cosh * lab_energy - sinh * pz_lab
    pz = cosh * pz_lab - sinh * lab_energy
    contraction = (
        ptt * p0 * p0 - 2.0 * p0 * (ptx * px + pty * py)
        + pxx * px * px + 2.0 * pxy * px * py + pyy * py * py + pzz * pz * pz
    )
    return contraction / (2.0 * temperature**2 * enthalpy)


@lru_cache(maxsize=8)
def bulk_delta_f_coefficients(temperature: float) -> tuple[float, float, float]:
    """(A, B, c_s^2) of delta f_bulk / f_0 = Pi [A + B Q(E*)], Q = ((1/3 - c_s^2) E* - m^2/(3 E*)) / T.

    Q(E*) is the Chapman-Enskog (relaxation-time) bulk shape. The two constants enforce, summed over the
    Boltzmann hadron resonance gas, Landau matching (no change of the energy density) and that the
    correction carries exactly the bulk pressure: sum_i int d^3p |p|^2/(3E) delta f_i = Pi.
    """
    from hic.lattice_eos import thermodynamics

    cs2 = float(thermodynamics(temperature)["sound_speed2"])
    states, _ = hadron_table()
    matrix = np.zeros((2, 2))
    momentum = np.linspace(1.0e-6, 30.0 * temperature + 3.0, 6000)
    for h in states:
        if h.name == "gamma":
            continue
        energy = np.sqrt(momentum**2 + h.mass**2)
        measure = h.degeneracy / (2.0 * math.pi**2 * HBARC**3) * momentum**2 * np.exp(-energy / temperature)
        shape = ((1.0 / 3.0 - cs2) * energy - h.mass**2 / (3.0 * energy)) / temperature
        pressure_weight = momentum**2 / (3.0 * energy)
        matrix[0, 0] += np.trapezoid(measure * energy, momentum)
        matrix[0, 1] += np.trapezoid(measure * energy * shape, momentum)
        matrix[1, 0] += np.trapezoid(measure * pressure_weight, momentum)
        matrix[1, 1] += np.trapezoid(measure * pressure_weight * shape, momentum)
    a, b = np.linalg.solve(matrix, np.asarray([0.0, 1.0]))
    return float(a), float(b), cs2


def bulk_delta_f(temperature: float, bulk: np.ndarray, rest_energy: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """delta f_bulk / f_0 for hadrons of rest-frame energy E* = u.p (see bulk_delta_f_coefficients)."""
    a, b, cs2 = bulk_delta_f_coefficients(float(temperature))
    shape = ((1.0 / 3.0 - cs2) * rest_energy - mass**2 / (3.0 * rest_energy)) / temperature
    return bulk * (a + b * shape)


BULK_RESCALING_LAMBDA = np.concatenate((np.linspace(0.02, 1.0, 197), np.linspace(1.005, 2.5, 300)))


@lru_cache(maxsize=8)
def bulk_rescaling_table(temperature: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Tables for the rescaled (positive-definite) bulk correction f_i = z f_eq,i(E_i(p / lambda)).

    With p = lambda q, f d^3p = z lambda^3 f_eq(q) d^3q: every species keeps its equilibrium momentum shape up to the
    common scale lambda, and its density scales by the common factor z lambda^3, so hadron ratios are unchanged.
    Summed over the Boltzmann hadron resonance gas, z lambda^3 = e_eq / I_e(lambda) keeps the energy density (Landau
    matching) and lambda solves P(lambda) = I_p(lambda) / I_e(lambda) e_eq = P_eq + Pi. Returns the lambda grid,
    P(lambda) / e_eq, the weight z lambda^3, e_eq and P_eq (GeV/fm^3). This is the momentum-rescaling form of Pratt
    and Torrieri, PRC 82, 044901 (2010), with Landau matching as in Bernhard's thesis (arXiv:1804.06469) and the
    "PTB" distribution of McNelis, Everett and Heinz, Comput. Phys. Commun. 258, 107604 (2021).
    """
    states, _ = hadron_table()
    lam = BULK_RESCALING_LAMBDA
    q = np.linspace(1.0e-6, 30.0 * temperature + 3.0, 3000)
    i_e = np.zeros(lam.size)
    i_p = np.zeros(lam.size)
    for h in states:
        if h.name == "gamma":
            continue
        measure = h.degeneracy / (2.0 * math.pi**2 * HBARC**3) * q**2 * np.exp(-np.sqrt(q**2 + h.mass**2) / temperature)
        p = lam[:, None] * q[None, :]
        energy = np.sqrt(p * p + h.mass**2)
        i_e += np.trapezoid(measure * energy, q, axis=1)
        i_p += np.trapezoid(measure * p * p / (3.0 * energy), q, axis=1)
    unit = int(np.argmin(np.abs(lam - 1.0)))
    e_eq, p_eq = float(i_e[unit]), float(i_p[unit])
    return lam, i_p / i_e, e_eq / i_e, e_eq, p_eq


def bulk_rescaling(temperature: float, bulk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lambda, z lambda^3) of the rescaled bulk correction for bulk pressures Pi (GeV/fm^3), see bulk_rescaling_table.

    Pi below the smallest tabulated pressure (P_eq + Pi -> 0, lambda = 0.02) is held at that limit.
    """
    lam, ratio, weight, e_eq, p_eq = bulk_rescaling_table(float(temperature))
    target = (p_eq + np.asarray(bulk, dtype=np.float64)) / e_eq
    scale = np.interp(target, ratio, lam)
    return scale, np.interp(scale, lam, weight)


def identified_species(state: np.ndarray) -> np.ndarray:
    """0 for pi+-, 1 for K+-, 2 for p and pbar, -1 otherwise: the identified hadrons of the mean-pT measurements
    (weakly decaying hyperons are final in the model and are not counted as protons)."""
    _, names = hadron_table()
    table = np.full(len(names), -1, dtype=np.int64)
    for k, members in enumerate((("pi+", "pi-"), ("K+", "K-"), ("p", "anti-p"))):
        table[[names[m] for m in members]] = k
    return table[np.asarray(state, dtype=np.int64)]


def cooper_frye_pool(
    args: argparse.Namespace,
    surface: SurfaceResult,
    rng: np.random.Generator,
    species: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Importance-weighted Cooper-Frye candidates (primaries at the freeze-out surface, before decays).

    Candidates are drawn with probability (envelope_c / sum envelope)(n_i / n_total) f_i(p*) and carry
    importance = max(p.dsigma, 0)/(E* envelope_c) (1 + delta f); pool_scale * sum(importance) over any
    subset estimates its Cooper-Frye dN/deta_s (= dN/dy by boost invariance). Momenta are (E, pz, px, py).
    """
    states, _ = hadron_table()
    if species is None:
        species = np.asarray([i for i, h in enumerate(states) if h.name != "gamma"])
    species = np.asarray(species, dtype=np.int64)
    state_mass = np.asarray([h.mass for h in states])

    envelope = np.abs(surface.d_sigma_tau) + np.abs(surface.d_sigma_x) + np.abs(surface.d_sigma_y)
    envelope = np.maximum(envelope.astype(np.float64), 1.0e-14)
    surface_probability = envelope / envelope.sum()
    densities = number_densities(args.freezeout_temperature)[species]
    candidate_count = getattr(args, "candidate_pool", None) or max(
        args.particles * 32, 40000 if args.particles <= 0 else 12000
    )

    cell = rng.choice(surface.tau.size, size=candidate_count, replace=True, p=surface_probability)
    candidate_state = species[rng.choice(species.size, size=candidate_count, replace=True, p=densities / densities.sum())]
    masses = state_mass[candidate_state]
    momentum_magnitude = sample_thermal_magnitudes(masses, args.freezeout_temperature, rng)
    bulk_mode = getattr(args, "bulk_delta_f", "ce")
    bulk_active = surface.bulk is not None and bulk_mode != "none" and bool(np.any(surface.bulk != 0.0))
    bulk_weight = 1.0
    if bulk_active and bulk_mode == "rescaled":
        scale, bulk_weight = bulk_rescaling(args.freezeout_temperature, surface.bulk[cell])
        momentum_magnitude = momentum_magnitude * scale

    cosine_theta = rng.uniform(-1.0, 1.0, size=candidate_count)
    sine_theta = np.sqrt(np.maximum(1.0 - cosine_theta * cosine_theta, 0.0))
    azimuth = rng.uniform(0.0, 2.0 * math.pi, size=candidate_count)
    rest_momentum = np.column_stack(
        (
            momentum_magnitude * cosine_theta,
            momentum_magnitude * sine_theta * np.cos(azimuth),
            momentum_magnitude * sine_theta * np.sin(azimuth),
        )
    )
    rest_energy = np.sqrt(momentum_magnitude * momentum_magnitude + masses * masses)

    eta_s = rng.uniform(-args.eta_window, args.eta_window, size=candidate_count)
    cosh_eta = np.cosh(eta_s)
    beta = np.column_stack(
        (
            np.tanh(eta_s),
            surface.velocity_x[cell] / cosh_eta,
            surface.velocity_y[cell] / cosh_eta,
        )
    ).astype(np.float64)
    lab_energy, lab_momentum = lorentz_boost(rest_energy, rest_momentum, beta)  # columns (z, x, y)
    momentum_tau = cosh_eta * lab_energy - np.sinh(eta_s) * lab_momentum[:, 0]
    p_dot_sigma = (
        momentum_tau * surface.d_sigma_tau[cell]
        + lab_momentum[:, 1] * surface.d_sigma_x[cell]
        + lab_momentum[:, 2] * surface.d_sigma_y[cell]
    )
    importance = np.maximum(p_dot_sigma, 0.0) / (rest_energy * envelope[cell]) * bulk_weight
    if surface.shear_xx is not None or (bulk_active and bulk_mode == "ce"):
        delta_f = np.zeros(candidate_count)
        if surface.shear_xx is not None:
            delta_f += shear_delta_f(args, surface, cell, eta_s, lab_energy, lab_momentum)
        if bulk_active and bulk_mode == "ce":
            delta_f += bulk_delta_f(args.freezeout_temperature, surface.bulk[cell], rest_energy, masses)
        importance = importance * np.clip(1.0 + delta_f, 0.0, None)
    if float(importance.sum()) <= 0.0:
        raise RuntimeError("The Cooper-Frye surface produced no positive contributions.")

    pool_scale = densities.sum() * float(envelope.sum()) / candidate_count
    return {
        "cell": cell, "state": candidate_state, "eta_s": eta_s, "importance": importance, "pool_scale": pool_scale,
        "four_momentum": np.column_stack((lab_energy, lab_momentum)), "rest_energy": rest_energy,
    }


def sample_cooper_frye_particles(
    args: argparse.Namespace,
    surface: SurfaceResult,
    rng: np.random.Generator,
    species: np.ndarray | None = None,
    decays: bool | None = None,
) -> ParticleResult:
    """Positive-contribution Cooper-Frye sampling of the hadron resonance gas, then resonance decays.

    ``species`` selects hadron-table states to emit (default: every hadron); ``decays`` defaults to
    ``not args.no_decays``. A large candidate pool is importance-weighted by max(p.dsigma, 0) and
    decayed; observables are pool averages over the final hadrons, while the displayed sample is a
    weighted draw of primaries together with their decay products.
    """
    states, _ = hadron_table()
    if decays is None:
        decays = not getattr(args, "no_decays", False)
    state_mass = np.asarray([h.mass for h in states])
    state_charge = np.asarray([h.charge for h in states])
    state_class = np.asarray([h.display_class for h in states])
    is_photon = np.asarray([h.name == "gamma" for h in states])
    pool = cooper_frye_pool(args, surface, rng, species)
    cell, candidate_state, eta_s, importance = pool["cell"], pool["state"], pool["eta_s"], pool["importance"]
    pool_scale = float(pool["pool_scale"])
    candidate_count = candidate_state.size

    # Candidates are drawn with probability (envelope_c / sum envelope)(n_i / n_total) f_i(p*), so
    # pool_scale * sum(importance) estimates the Cooper-Frye integral dN/deta_s (= dN/dy by boost
    # invariance) of whatever subset of the pool is summed.
    dn_dy_primaries = pool_scale * float(importance.sum())
    expected_in_window = dn_dy_primaries * 2.0 * args.eta_window

    four_momentum = pool["four_momentum"]  # (E, pz, px, py)
    if decays:
        final_state, final_momentum, origin = decay_all(candidate_state, four_momentum, rng)
    else:
        final_state, final_momentum, origin = candidate_state, four_momentum, np.arange(candidate_count)
    hadron = ~is_photon[final_state]
    final_state, final_momentum, origin = final_state[hadron], final_momentum[hadron], origin[hadron]
    weight = importance[origin]
    px, py = final_momentum[:, 2], final_momentum[:, 3]
    pt = np.hypot(px, py)
    mt = np.sqrt(pt * pt + state_mass[final_state] ** 2)
    phi = np.arctan2(py, px)
    charged = state_charge[final_state] != 0
    final_class = state_class[final_state]
    charged_weight = weight * charged
    norm = max(float(charged_weight.sum()), 1.0e-300)

    dn_dy = np.asarray([pool_scale * float(weight[final_class == k].sum()) for k in range(len(CLASS_NAMES))])
    identified = identified_species(final_state)
    mean_pt_identified = np.asarray([
        float(np.sum((weight * pt)[identified == k]) / max(float(weight[identified == k].sum()), 1.0e-300))
        for k in range(len(CLASS_NAMES))
    ])

    flow = flow_pair_sums(pool_scale * weight, pt, phi, charged, identified, origin, candidate_count)

    if args.particles > 0:
        primary_count = args.particles
    else:
        primary_count = max(1, int(rng.poisson(expected_in_window)))
    primary_count = min(primary_count, int(np.count_nonzero(importance > 0.0)))
    selected = rng.choice(candidate_count, size=primary_count, replace=False, p=importance / importance.sum())
    shown = np.isin(origin, selected)
    source = origin[shown]
    return ParticleResult(
        species=final_class[shown].astype(np.int8),
        hadron_id=final_state[shown].astype(np.int16),
        parent_id=candidate_state[source].astype(np.int16),
        charge=state_charge[final_state[shown]].astype(np.int8),
        mass=state_mass[final_state[shown]].astype(np.float32),
        tau=surface.tau[cell[source]].astype(np.float32),
        eta_s=eta_s[source].astype(np.float32),
        x=surface.x[cell[source]].astype(np.float32),
        y=surface.y[cell[source]].astype(np.float32),
        energy=final_momentum[shown, 0].astype(np.float32),
        momentum_longitudinal=final_momentum[shown, 1].astype(np.float32),
        momentum_x=px[shown].astype(np.float32),
        momentum_y=py[shown].astype(np.float32),
        cooper_frye_weight=weight[shown].astype(np.float32),
        primaries=int(primary_count),
        mean_pt=float(np.sum(charged_weight * pt) / norm),
        # The impact parameter is along +y in this event geometry.
        v2=float(np.sum(charged_weight * np.cos(2.0 * (phi - 0.5 * math.pi))) / norm),
        v3=float(np.sum(charged_weight * np.cos(3.0 * phi)) / norm),
        dn_dy=dn_dy,
        mean_pt_identified=mean_pt_identified,
        dnch_dy=pool_scale * float(charged_weight.sum()),
        # dN/deta = dN/dy * dy/deta, with dy/deta = pT/mT at midrapidity.
        dnch_deta=pool_scale * float(np.sum(charged_weight * pt / mt)),
        dn_dy_primaries=dn_dy_primaries,
        expected_in_window=expected_in_window,
        flow=flow,
    )


def participant_eccentricities(
    energy_density: np.ndarray, axis: np.ndarray, harmonics: tuple[int, ...] = (2, 3)
) -> dict[int, tuple[float, float]]:
    """(epsilon_n, Psi_n) with epsilon_n exp(i n Psi_n) = -<r^n exp(i n phi)> / <r^n>, about the centroid."""
    yy, xx = np.meshgrid(axis.astype(np.float64), axis.astype(np.float64), indexing="ij")
    weight = np.clip(energy_density.astype(np.float64), 0.0, None)
    total = weight.sum()
    x = xx - float((weight * xx).sum() / total)
    y = yy - float((weight * yy).sum() / total)
    r = np.hypot(x, y)
    phi = np.arctan2(y, x)
    result = {}
    for n in harmonics:
        moment = -np.sum(weight * r**n * np.exp(1j * n * phi)) / np.sum(weight * r**n)
        result[n] = (float(abs(moment)), float(np.angle(moment) / n))
    return result


def eos_entropy_at_tsw(args: argparse.Namespace, eos: EquationOfState) -> float:
    table_temperature = np.asarray(eos.table_temperature)
    e_sw = float(np.interp(args.freezeout_temperature, table_temperature, np.asarray(eos.table_energy)))
    p_sw = float(np.interp(args.freezeout_temperature, table_temperature, np.asarray(eos.table_pressure)))
    return (e_sw + p_sw) / args.freezeout_temperature


def entropy_closure(
    args: argparse.Namespace,
    eos: EquationOfState,
    hydro: HydroResult,
    surface: SurfaceResult,
    dx: float,
) -> tuple[float, float]:
    """Entropy above T_sw at tau0 and entropy flux s(T_sw) u.dsigma through the isotherm (per unit eta).

    Fluid elements only cool in ideal hydrodynamics, so the two agree up to numerical entropy
    production; a mismatch signals a wrong surface (missing pieces or wrong normals).
    """
    energy = torch.as_tensor(hydro.energy_density[0], dtype=torch.float64)
    temperature = hydro.temperature[0].astype(np.float64)
    pressure = eos.pressure(energy).numpy()
    hot = temperature >= args.freezeout_temperature
    entropy = np.where(hot, (energy.numpy() + pressure) / np.maximum(temperature, 1.0e-12), 0.0)
    gamma0 = 1.0 / np.sqrt(1.0 - hydro.velocity_x[0].astype(np.float64) ** 2 - hydro.velocity_y[0].astype(np.float64) ** 2)
    initial = float(np.sum(args.tau0 * entropy * gamma0) * dx * dx)

    s_sw = eos_entropy_at_tsw(args, eos)
    vx = surface.velocity_x.astype(np.float64)
    vy = surface.velocity_y.astype(np.float64)
    gamma = 1.0 / np.sqrt(1.0 - vx * vx - vy * vy)
    u_dsigma = gamma * (surface.d_sigma_tau + vx * surface.d_sigma_x + vy * surface.d_sigma_y)
    return initial, float(s_sw * np.sum(u_dsigma))


def flow_audit(particles: ParticleResult, hydro: HydroResult, axis: np.ndarray | None) -> dict[str, float]:
    result: dict[str, float] = {}
    if axis is None:
        return result
    planes = participant_eccentricities(hydro.energy_density[0], axis)
    for n in FLOW_HARMONICS:
        eps, psi = planes[n]
        q = particles.flow[f"q{n}_ref"]
        v2_sq = float(particles.flow[f"v{n}_ref_num"]) / max(float(particles.flow[f"v{n}_ref_den"]), 1.0e-300)
        result[f"eps{n}_participant"] = eps
        result[f"psi{n}_participant"] = psi
        result[f"v{n}_participant_plane"] = float(q[0] * math.cos(n * psi) + q[1] * math.sin(n * psi))
        result[f"v{n}_two_particle"] = math.copysign(math.sqrt(abs(v2_sq)), v2_sq)
    return result


def physics_audit(
    args: argparse.Namespace,
    geometry: EventGeometry,
    preequilibrium: PreEquilibriumResult,
    hydro: HydroResult,
    surface: SurfaceResult,
    particles: ParticleResult,
    entropy: tuple[float, float],
    eos: EquationOfState,
    axis: np.ndarray | None = None,
) -> dict[str, object]:
    initial_entropy, surface_entropy = entropy
    entropy_ratio = surface_entropy / max(initial_entropy, 1.0e-12)
    finite_fields = bool(
        np.all(np.isfinite(hydro.energy_density))
        and np.all(np.isfinite(hydro.velocity_x))
        and np.all(np.isfinite(hydro.velocity_y))
        and np.all(np.isfinite(preequilibrium.landau_energy_density))
        and np.all(np.isfinite(preequilibrium.landau_residual))
    )
    temperature_rises = int(np.count_nonzero(np.diff(hydro.max_temperature) > 2.0e-3))
    preequilibrium_speed = np.sqrt(preequilibrium.velocity_x**2 + preequilibrium.velocity_y**2)
    preequilibrium_peak_energy = np.max(preequilibrium.energy_density, axis=(1, 2))
    final_preequilibrium_energy = np.maximum(preequilibrium.landau_energy_density[-1], 0.0)
    mean_preequilibrium_flow = float(
        np.sum(final_preequilibrium_energy * preequilibrium_speed[-1])
        / max(float(np.sum(final_preequilibrium_energy)), 1.0e-12)
    )
    qgp_cells_at_hydrodynamization = int(np.count_nonzero(hydro.temperature[0] >= 0.165))
    initial_preequilibrium_flow = float(np.max(preequilibrium_speed[0]))
    # Handoff errors are judged on the medium that is particlized (T >= T_sw at tau0), like the
    # Landau eigen-residual below; dilute fast cells near the vacuum only test the precision of the
    # primitive-variable recovery and are reported separately.
    handoff_medium = hydro.temperature[0] >= args.freezeout_temperature
    velocity_mismatch = np.hypot(
        hydro.velocity_x[0] - preequilibrium.velocity_x[-1],
        hydro.velocity_y[0] - preequilibrium.velocity_y[-1],
    )
    temperature_mismatch = np.abs(hydro.temperature[0] - preequilibrium.effective_temperature[-1])
    handoff_velocity_error = float(np.max(velocity_mismatch[handoff_medium])) if np.any(handoff_medium) else np.inf
    handoff_peak_energy_error = abs(
        float(np.max(hydro.energy_density[0])) - float(np.max(preequilibrium.landau_energy_density[-1]))
    )
    matched_medium = preequilibrium.effective_temperature >= args.freezeout_temperature
    max_landau_eigen_residual = float(
        np.max(preequilibrium.landau_residual[matched_medium]) if np.any(matched_medium) else np.inf
    )
    handoff_temperature_error = (
        float(np.max(temperature_mismatch[handoff_medium])) if np.any(handoff_medium) else np.inf
    )
    audit = {
        "passed": bool(
            finite_fields
            and float(np.min(hydro.energy_density)) >= 0.0
            and float(np.max(hydro.max_velocity)) < 1.0
            and surface.tau.size >= 100
            and (args.particles <= 0 or particles.primaries == args.particles)
            # Ideal fluid: entropy is conserved, so the isotherm must carry it all (to 5%). Viscous fluid:
            # entropy is produced, so the flux may exceed the initial entropy (bounded loosely: eta/s = 0.16
            # with the free-streaming stress gives ~1.3, adding (zeta/s)_max = 0.1 ~1.5).
            and (
                abs(entropy_ratio - 1.0) < 0.05
                if not viscous_parameters(args).active
                else 0.97 < entropy_ratio < 2.0
            )
            # The displayed sample can be empty (one primary that decays only to photons, e.g. pi0 -> gamma gamma).
            and float(np.min(particles.cooper_frye_weight, initial=0.0)) >= 0.0
            # Converging transverse flow (e.g. a cold hole between hot spots filling in) can compress and
            # reheat the fluid, so the hottest cell need not cool monotonically. What ideal hydro with
            # expansion cannot do is exceed the initial peak: that would signal an instability.
            and float(np.max(hydro.max_temperature)) <= float(hydro.max_temperature[0]) + 2.0e-3
            and np.all(np.diff(preequilibrium.tau) > 0.0)
            and float(np.max(preequilibrium_speed)) < 1.0
            and int(np.count_nonzero(np.diff(preequilibrium_peak_energy) > 1.0e-3)) == 0
            and qgp_cells_at_hydrodynamization > 0
            and initial_preequilibrium_flow < 1.0e-5
            and handoff_velocity_error < 1.0e-3
            and handoff_peak_energy_error < 1.0e-3
            and handoff_temperature_error < 1.0e-5
            and max_landau_eigen_residual < 1.0e-3
        ),
        "finite_fields": finite_fields,
        "n_part": geometry.n_part,
        "n_coll": geometry.n_coll,
        "preequilibrium_snapshots": int(preequilibrium.tau.size),
        "preequilibrium_tau_start_fm_c": float(preequilibrium.tau[0]),
        "preequilibrium_tau_end_fm_c": float(preequilibrium.tau[-1]),
        "max_preequilibrium_flow": float(np.max(preequilibrium_speed)),
        "energy_weighted_mean_preequilibrium_flow": mean_preequilibrium_flow,
        "initial_preequilibrium_flow": initial_preequilibrium_flow,
        "initial_max_landau_effective_temperature_gev": float(np.max(preequilibrium.effective_temperature[0])),
        "handoff_max_landau_effective_temperature_gev": float(np.max(preequilibrium.effective_temperature[-1])),
        "landau_handoff_velocity_linf_error": handoff_velocity_error,
        "landau_handoff_peak_energy_error": handoff_peak_energy_error,
        "landau_handoff_temperature_linf_error_gev": handoff_temperature_error,
        "landau_handoff_velocity_linf_error_all_cells": float(np.max(velocity_mismatch)),
        "landau_handoff_temperature_linf_error_all_cells_gev": float(np.max(temperature_mismatch)),
        "max_landau_eigen_residual": max_landau_eigen_residual,
        "qgp_cells_at_hydrodynamization": qgp_cells_at_hydrodynamization,
        "hydro_snapshots": int(hydro.tau.size),
        "initial_max_temperature_gev": float(hydro.max_temperature[0]),
        "final_max_temperature_gev": float(hydro.max_temperature[-1]),
        "max_transverse_velocity": float(np.max(hydro.max_velocity)),
        "max_temperature_rise_count": temperature_rises,
        "max_temperature_excess_over_initial_gev": float(np.max(hydro.max_temperature) - hydro.max_temperature[0]),
        "freezeout_cells": int(surface.tau.size),
        "freezeout_heating_elements": int(np.count_nonzero(surface.heating)),
        "sampled_primaries": particles.primaries,
        "sampled_particles": int(particles.species.size),
        "entropy_at_tau0_above_tsw": initial_entropy,
        "entropy_flux_through_freezeout": surface_entropy,
        "entropy_flux_ratio": entropy_ratio,
        "eta_over_s": viscous_parameters(args).eta_over_s,
        "zeta_over_s_max": viscous_parameters(args).zeta_over_s_max,
        "eta_over_s_slope": viscous_parameters(args).eta_over_s_slope,
        "dn_dy_pion": float(particles.dn_dy[0]),
        "dn_dy_kaon": float(particles.dn_dy[1]),
        "dn_dy_baryon": float(particles.dn_dy[2]),
        "dn_dy_primaries": particles.dn_dy_primaries,
        "dnch_dy": particles.dnch_dy,
        "dnch_deta": particles.dnch_deta,
        "entropy_per_charged_hadron": surface_entropy / max(particles.dnch_deta, 1.0e-12),
        "hrg_to_eos_entropy_ratio_at_tsw": hrg_thermodynamics(args.freezeout_temperature)["s"] / eos_entropy_at_tsw(args, eos),
        "mean_pt_charged_pion_gev": float(particles.mean_pt_identified[0]),
        "mean_pt_charged_kaon_gev": float(particles.mean_pt_identified[1]),
        "mean_pt_proton_antiproton_gev": float(particles.mean_pt_identified[2]),
        "expected_primaries_in_eta_window": particles.expected_in_window,
        **flow_audit(particles, hydro, axis),
        "mean_pt_gev": particles.mean_pt,
        "v2_reaction_plane": particles.v2,
        "v3_reaction_plane": particles.v3,
    }
    return audit


def save_event_cache(
    args: argparse.Namespace,
    device: torch.device,
    geometry: EventGeometry,
    preequilibrium: PreEquilibriumResult,
    hydro: HydroResult,
    surface: SurfaceResult,
    particles: ParticleResult,
    axis: np.ndarray,
    audit: dict[str, object],
) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        format_version=np.asarray("hic_blender_event_v5"),
        physics_model=np.asarray(
            "MC-Glauber + transverse collisionless pre-equilibrium + Landau matching + "
            "boost-invariant 2+1D ideal relativistic hydrodynamics + Cooper-Frye"
        ),
        afterburner=np.asarray(
            "resonance decays at the parent's freeze-out point; no hadronic rescattering, final hadrons free-stream"
        ),
        device=np.asarray(str(device)),
        beam_system=np.asarray("Au+Au"),
        sqrt_snn_gev=np.asarray(args.sqrt_snn, dtype=np.float32),
        impact_parameter=np.asarray(args.impact_parameter, dtype=np.float32),
        seed=np.asarray(args.seed, dtype=np.int32),
        tau_initial=np.asarray(args.tau_initial, dtype=np.float32),
        tau0=np.asarray(args.tau0, dtype=np.float32),
        freezeout_temperature=np.asarray(args.freezeout_temperature, dtype=np.float32),
        eta_window=np.asarray(args.eta_window, dtype=np.float32),
        grid_axis=axis.astype(np.float32),
        n_part=np.asarray(geometry.n_part, dtype=np.int16),
        n_coll=np.asarray(geometry.n_coll, dtype=np.int32),
        nucleus_a_xyz=geometry.nucleus_a_xyz.astype(np.float32),
        nucleus_b_xyz=geometry.nucleus_b_xyz.astype(np.float32),
        participant_a=geometry.participant_a.astype(np.uint8),
        participant_b=geometry.participant_b.astype(np.uint8),
        collision_centers=geometry.collision_centers.astype(np.float32),
        preeq_tau=preequilibrium.tau,
        preeq_energy_density=preequilibrium.energy_density,
        preeq_momentum_x=preequilibrium.momentum_x,
        preeq_momentum_y=preequilibrium.momentum_y,
        preeq_stress_xx=preequilibrium.stress_xx,
        preeq_stress_xy=preequilibrium.stress_xy,
        preeq_stress_yy=preequilibrium.stress_yy,
        preeq_landau_energy_density=preequilibrium.landau_energy_density,
        preeq_effective_temperature=preequilibrium.effective_temperature,
        preeq_velocity_x=preequilibrium.velocity_x,
        preeq_velocity_y=preequilibrium.velocity_y,
        preeq_landau_residual=preequilibrium.landau_residual,
        hydro_tau=hydro.tau,
        energy_density=hydro.energy_density,
        temperature=hydro.temperature,
        velocity_x=hydro.velocity_x,
        velocity_y=hydro.velocity_y,
        max_temperature=hydro.max_temperature,
        max_velocity=hydro.max_velocity,
        total_energy_per_rapidity=hydro.total_energy_per_rapidity,
        eccentricity2=hydro.eccentricity2,
        freezeout_tau_map=hydro.freezeout_tau,
        surface_tau=surface.tau,
        surface_x=surface.x,
        surface_y=surface.y,
        surface_velocity_x=surface.velocity_x,
        surface_velocity_y=surface.velocity_y,
        surface_d_sigma_tau=surface.d_sigma_tau,
        surface_d_sigma_x=surface.d_sigma_x,
        surface_d_sigma_y=surface.d_sigma_y,
        surface_heating=surface.heating.astype(np.uint8),
        particle_species_names=SPECIES_NAMES,
        particle_species=particles.species,
        hadron_names=np.asarray([h.name for h in hadron_table()[0]]),
        particle_hadron_id=particles.hadron_id,
        particle_parent_id=particles.parent_id,
        particle_charge=particles.charge,
        particle_mass=particles.mass,
        particle_tau=particles.tau,
        particle_eta_s=particles.eta_s,
        particle_x=particles.x,
        particle_y=particles.y,
        particle_energy=particles.energy,
        particle_momentum_longitudinal=particles.momentum_longitudinal,
        particle_momentum_x=particles.momentum_x,
        particle_momentum_y=particles.momentum_y,
        particle_cooper_frye_weight=particles.cooper_frye_weight,
        mean_pt=np.asarray(particles.mean_pt, dtype=np.float32),
        v2=np.asarray(particles.v2, dtype=np.float32),
        v3=np.asarray(particles.v3, dtype=np.float32),
    )
    audit_path = args.audit_output or args.output.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="ascii")
    print(f"Saved event cache: {args.output}")
    print(f"Saved physics audit: {audit_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a physics-driven heavy-ion event cache for Blender.")
    parser.add_argument("--output", type=Path, default=Path("outputs/blender_physics_event.npz"))
    parser.add_argument("--audit-output", type=Path, default=None)
    parser.add_argument("--eos-table", type=Path, default=Path("data/eos_table.csv"))
    parser.add_argument("--impact-parameter", type=float, default=5.7)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sqrt-snn", type=float, default=200.0, help="Collision energy per nucleon pair in GeV.")
    parser.add_argument("--mass-number", type=int, default=197)
    parser.add_argument("--radius", type=float, default=6.38)
    parser.add_argument("--skin-depth", type=float, default=0.535)
    parser.add_argument("--nucleus-beta2", type=float, default=0.0,
                        help="Quadrupole deformation of the Woods-Saxon surface (0: spherical); nuclei are randomly oriented.")
    parser.add_argument("--nucleus-gamma", type=float, default=0.0, help="Triaxiality in degrees (0: prolate, 60: oblate).")
    parser.add_argument("--nucleus-beta4", type=float, default=0.0, help="Hexadecapole deformation of the Woods-Saxon surface.")
    parser.add_argument("--inelastic-cross-section", type=float, default=4.2, help="fm^2")
    parser.add_argument("--nucleon-width", type=float, default=0.45, help="fm")
    parser.add_argument("--nucleon-constituents", type=int, default=0,
                        help="Gaussian constituents inside each nucleon (0: smooth nucleon); --nucleon-width stays the width of the whole.")
    parser.add_argument("--constituent-width", type=float, default=0.3, help="Width of a constituent in fm, below --nucleon-width.")
    parser.add_argument("--nucleon-min-distance", type=float, default=0.0,
                        help="Minimum distance between the nucleons of a nucleus in fm (TRENTo d_min; 0: none).")
    parser.add_argument("--collision-profile", choices=("disc", "gaussian"), default="disc",
                        help="Nucleon-nucleon collisions: black discs, or TRENTo's Gaussian overlap probability.")
    parser.add_argument("--binary-fraction", type=float, default=0.14)
    parser.add_argument(
        "--fluctuation-k",
        type=float,
        default=0.0,
        help="Gamma shape k of per-participant (and per-collision) source weights, mean 1 and variance 1/k (0: none).",
    )
    parser.add_argument(
        "--reduced-thickness-p",
        type=float,
        default=None,
        help="Deposit the generalized mean ((T_A^p + T_B^p)/2)^(1/p) of the participant thicknesses (TRENTo; "
        "p = 0 is sqrt(T_A T_B)) instead of the wounded + binary mix; --binary-fraction is then unused.",
    )
    parser.add_argument("--grid-size", type=int, default=160)
    parser.add_argument("--extent", type=float, default=12.0, help="Transverse half-width in fm.")
    parser.add_argument(
        "--initial-peak-energy",
        type=float,
        default=6.0,
        help="GeV/fm^3; per-event normalization of the Landau-frame peak at tau0 (ignored with --energy-scale)",
    )
    parser.add_argument(
        "--energy-scale",
        type=float,
        default=None,
        help="Global normalization: e(tau0) = scale x Landau-matched source (GeV/fm^3 per participant/fm^2 "
        "after free streaming). Use it to compare centralities; calibrate with hic.calibrate_normalization.",
    )
    parser.add_argument("--tau-initial", type=float, default=0.1, help="Pre-equilibrium formation time in fm/c.")
    parser.add_argument("--tau0", type=float, default=0.6, help="fm/c")
    parser.add_argument("--preeq-snapshots", type=int, default=9)
    parser.add_argument("--preeq-angles", type=int, default=48)
    parser.add_argument("--tau-max", type=float, default=14.0, help="fm/c")
    parser.add_argument("--snapshot-dt", type=float, default=0.08, help="fm/c")
    parser.add_argument("--cfl", type=float, default=0.24)
    parser.add_argument("--freezeout-temperature", type=float, default=0.145, help="GeV")
    parser.add_argument("--eta-window", type=float, default=0.8)
    parser.add_argument(
        "--particles",
        type=int,
        default=900,
        help="Number of displayed hadrons drawn at the freeze-out surface (before decays); 0 draws Poisson(<N>) "
        "from the Cooper-Frye multiplicity in |eta_s| < eta-window.",
    )
    parser.add_argument("--no-decays", action="store_true", help="Keep resonances undecayed (diagnostics).")
    parser.add_argument("--eta-over-s", type=float, default=0.0, help="Shear viscosity to entropy ratio (0: ideal fluid).")
    parser.add_argument("--eta-over-s-slope", type=float, default=0.0,
                        help="d(eta/s)/dT above the kink in 1/GeV (eta/s(T) = eta-over-s + slope (T - T_kink)).")
    parser.add_argument("--eta-over-s-low-slope", type=float, default=0.0, help="d(eta/s)/dT below the kink in 1/GeV.")
    parser.add_argument("--eta-kink-temperature", type=float, default=0.154, help="GeV")
    parser.add_argument("--shear-relaxation", type=float, default=5.0, help="b_pi in T tau_pi = b_pi eta/s.")
    parser.add_argument("--second-order", choices=("basic", "dnmr"), default="basic",
                        help="basic: only the pi theta and Pi theta terms; dnmr: also the pi pi, pi sigma, Pi sigma and "
                        "pi:sigma couplings of the 14-moment approximation.")
    parser.add_argument(
        "--zeta-over-s-max", type=float, default=0.0,
        help="Peak of the bulk viscosity to entropy ratio, a Lorentzian in T (0: no bulk viscosity).",
    )
    parser.add_argument(
        "--bulk-delta-f", choices=("ce", "rescaled", "none"), default="ce",
        help="Bulk correction at particlization: ce = linear Chapman-Enskog delta f (clipped at f >= 0; valid for "
        "|Pi| << P), rescaled = positive momentum rescaling f_eq(p / lambda) with Landau matching (hadron ratios "
        "unchanged), none = no bulk correction.",
    )
    parser.add_argument("--zeta-peak-temperature", type=float, default=0.165, help="GeV")
    parser.add_argument("--zeta-width", type=float, default=0.03, help="GeV")
    parser.add_argument("--zeta-skewness", type=float, default=0.0,
                        help="Width zeta-width (1 + skewness) above the peak and (1 - skewness) below.")
    parser.add_argument(
        "--initial-shear", choices=("ns", "zero", "free-streaming"), default="ns",
        help="Viscous stresses at tau0: Navier-Stokes values from the initial flow, zero, or the full "
        "anisotropic stress of the free-streaming stage (its Landau-frame shear and bulk parts).",
    )
    parser.add_argument(
        "--candidate-pool",
        type=int,
        default=None,
        help="Size of the importance-weighted Cooper-Frye pool used for observables (default: 32x particles, "
        "at least 12000; 40000 with --particles 0).",
    )
    parser.add_argument("--energy-floor", type=float, default=1.0e-8)
    parser.add_argument(
        "--solver",
        choices=("kt", "rusanov"),
        default="kt",
        help="Transport scheme: second-order Kurganov-Tadmor (default) or the first-order Rusanov update.",
    )
    parser.add_argument("--cpu", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


@dataclass
class EventResult:
    device: torch.device
    axis: np.ndarray
    geometry: EventGeometry
    preequilibrium: PreEquilibriumResult
    hydro: HydroResult
    surface: SurfaceResult
    particles: ParticleResult
    audit: dict[str, object]


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.impact_parameter <= 2.0 * args.radius + 2.0:
        raise SystemExit("impact parameter is outside the supported Au+Au geometry")
    table_max_energy = read_eos_table(args.eos_table)[0][-1]
    if getattr(args, "energy_scale", None) is None and args.initial_peak_energy > table_max_energy:
        raise SystemExit(
            f"initial peak energy exceeds the supplied EoS table range ({table_max_energy:g} GeV/fm^3)"
        )
    if not 0.0 < args.tau_initial < args.tau0:
        raise SystemExit("tau-initial must be positive and smaller than tau0")
    if getattr(args, "fluctuation_k", 0.0) < 0.0:
        raise SystemExit("fluctuation-k must be positive (or 0 for no fluctuations)")
    constituents = getattr(args, "nucleon_constituents", 0)
    if constituents < 0 or (constituents and not 0.0 < args.constituent_width < args.nucleon_width):
        raise SystemExit("nucleon-constituents must not be negative, and constituent-width must lie between 0 and nucleon-width")
    if args.preeq_snapshots < 2 or args.preeq_angles < 8:
        raise SystemExit("pre-equilibrium requires at least 2 snapshots and 8 angular streams")


def simulate(args: argparse.Namespace, verbose: bool = True) -> EventResult:
    """Run Glauber -> pre-equilibrium -> hydro -> freeze-out -> Cooper-Frye for one event."""
    validate_args(args)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if verbose:
        print(f"Device: {device}")
        if device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    torch.set_grad_enabled(False)
    rng = np.random.default_rng(args.seed)
    xx, yy, dx = make_grid(args.grid_size, args.extent, device)
    axis = np.linspace(-args.extent, args.extent, args.grid_size, dtype=np.float32)
    eos = build_table_eos(args.eos_table)
    geometry = build_event_geometry(args, xx, yy, rng)
    if verbose:
        print(f"Glauber event: b={args.impact_parameter:.2f} fm, Npart={geometry.n_part}, Ncoll={geometry.n_coll}")
    preequilibrium = evolve_pre_equilibrium(args, geometry.source, eos)
    hydro = evolve_hydrodynamics(args, preequilibrium, eos, xx, yy, dx)
    surface = build_freezeout_surface(hydro, axis, dx)
    particles = sample_cooper_frye_particles(args, surface, rng)
    entropy = entropy_closure(args, eos, hydro, surface, dx)
    audit = physics_audit(args, geometry, preequilibrium, hydro, surface, particles, entropy, eos, axis)
    return EventResult(device, axis, geometry, preequilibrium, hydro, surface, particles, audit)


def main() -> None:
    args = parse_args()
    result = simulate(args)
    surface, particles, audit = result.surface, result.particles, result.audit
    save_event_cache(
        args, result.device, result.geometry, result.preequilibrium, result.hydro, surface, particles, result.axis, audit
    )
    print(
        f"Particlization: elements={surface.tau.size}, primaries={particles.primaries}, final hadrons={particles.species.size}, "
        f"mean pT={particles.mean_pt:.3f} GeV, v2={particles.v2:.4f}, "
        f"dNch/deta={particles.dnch_deta:.1f}, entropy ratio={audit['entropy_flux_ratio']:.3f}"
    )
    if not audit["passed"]:
        raise SystemExit("Physics audit failed. Inspect the generated audit JSON.")


if __name__ == "__main__":
    main()
