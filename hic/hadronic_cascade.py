"""Simplified hadronic afterburner: Boltzmann transport of the particlized hadron resonance gas.

After Cooper-Frye particlization the hadrons keep scattering until the gas is too dilute (kinetic
freeze-out). This module follows them with a test-particle Boltzmann cascade:

* **Initial state.** Unweighted primaries are drawn from the importance-weighted Cooper-Frye pool
  (``blender_event_pipeline.cooper_frye_pool``), N_test independent samples at once. Boost invariance
  is used to spread them over a space-time rapidity slab |eta_s| < eta_slab: each drawn candidate is
  moved to a new eta_s and its momentum boosted by the same rapidity. A hadron enters the cascade at
  its emission point t = tau cosh eta_s, z = tau sinh eta_s.
* **Collisions.** Stochastic collision criterion (Xu & Greiner, PRC 71, 064901 (2005)): two particles in
  the same cell of volume dV collide during dt with probability v_rel sigma dt / (N_test dV), with the
  Moller velocity v_rel = sqrt((p1.p2)^2 - m1^2 m2^2) / (E1 E2). Cells are shifted randomly every step.
  With N_test test particles per physical hadron and sigma / N_test, the method converges to the
  Boltzmann equation.
* **Cross sections.** Energy-independent additive-quark-model (AQM) totals,
  sigma = 40 mb (2/3)^(number of mesons) (1 - 0.4 s1/q1)(1 - 0.4 s2/q2), treated as isotropic elastic
  scattering. Resonance formation (pi N -> Delta, pi pi -> rho, ...) is not modeled explicitly: its
  momentum exchange is represented by the elastic part, its time delay is not.
* **Annihilation.** Non-strange baryon-antibaryon pairs annihilate into n pions (n ~ Poisson(sqrt(s)/0.38 GeV),
  flat n-body phase space with RAMBO) with sigma_ann = 50 mb (p_lab / GeV)^-0.6, capped at 150 mb.
  The inverse process (n pi -> B Bbar) is not included, as in UrQMD and SMASH.
* **Decays.** Resonances decay in flight after an exponential proper lifetime hbar/Gamma (time-dilated);
  products enter the cascade. Whatever is left at the end is decayed with ``hadrons.decay_all``.

Momenta are (E, px, py, pz) and positions (x, y, z) in GeV and fm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hic.hadrons import HBARC, _decay_three_body, _decay_two_body, boost, decay_all, hadron_table

MB_TO_FM2 = 0.1


@dataclass
class CascadeSettings:
    n_test: int = 8  # test particles per physical hadron
    eta_slab: float = 2.0  # primaries are spread over |eta_s| < eta_slab
    dt: float = 0.2  # fm/c
    t_end: float = 30.0  # fm/c (lab time)
    cell_size: float = 1.5  # fm
    cross_section_scale: float = 1.0  # multiplies every cross section (0: free streaming + decays)
    annihilation: bool = True


@dataclass
class CascadeResult:
    state: np.ndarray  # hadron-table ids of the final hadrons
    momentum: np.ndarray  # (E, px, py, pz)
    position: np.ndarray  # (x, y, z) at the last interaction/decay or at t_end
    last_time: np.ndarray  # time of the last collision or of formation
    collisions: int
    annihilations: int
    decays_in_flight: int
    max_probability: float
    n_test: int


def _species_arrays():
    states, _ = hadron_table()
    mass = np.asarray([h.mass for h in states])
    baryon = np.asarray([h.baryon for h in states])
    strange = np.abs(np.asarray([h.strangeness for h in states]))
    charge = np.asarray([h.charge for h in states])
    width = np.asarray([h.width for h in states])
    unstable = np.asarray([not h.stable for h in states])
    photon = np.asarray([h.name == "gamma" for h in states])
    quarks = np.where(baryon != 0, 3.0, 2.0)
    aqm_factor = (2.0 / 3.0) ** (baryon == 0) * (1.0 - 0.4 * np.minimum(strange, quarks) / quarks)
    return states, mass, baryon, strange, charge, width, unstable, photon, aqm_factor


def sample_primaries(args, surface, rng: np.random.Generator, settings: CascadeSettings):
    """N_test Cooper-Frye samples of the primaries in |eta_s| < eta_slab: (state, momentum, position, time)."""
    from hic.blender_event_pipeline import cooper_frye_pool

    pool = cooper_frye_pool(args, surface, rng)
    importance = pool["importance"]
    dn_deta = float(pool["pool_scale"]) * float(importance.sum())
    count = int(rng.poisson(settings.n_test * dn_deta * 2.0 * settings.eta_slab))
    chosen = rng.choice(importance.size, size=count, replace=True, p=importance / importance.sum())
    four = pool["four_momentum"][chosen]  # (E, pz, px, py)
    old_eta = pool["eta_s"][chosen]
    new_eta = rng.uniform(-settings.eta_slab, settings.eta_slab, count)
    shift = new_eta - old_eta
    energy = np.cosh(shift) * four[:, 0] + np.sinh(shift) * four[:, 1]
    pz = np.cosh(shift) * four[:, 1] + np.sinh(shift) * four[:, 0]
    momentum = np.column_stack((energy, four[:, 2], four[:, 3], pz))
    cell = pool["cell"][chosen]
    tau = surface.tau[cell].astype(np.float64)
    position = np.column_stack((surface.x[cell], surface.y[cell], tau * np.sinh(new_eta))).astype(np.float64)
    time = tau * np.cosh(new_eta)
    return pool["state"][chosen].astype(np.int64), momentum, position, time


def _lifetimes(state, momentum, rng, width, unstable, mass):
    """Lab-frame decay delays (inf for stable states or states without a width)."""
    delay = np.full(state.size, np.inf)
    decaying = unstable[state] & (width[state] > 0.0)
    if np.any(decaying):
        gamma = momentum[decaying, 0] / mass[state[decaying]]
        delay[decaying] = gamma * HBARC / width[state[decaying]] * rng.exponential(size=int(decaying.sum()))
    return delay


def _decay_once(state, momentum, rng, states):
    """One generation of decays: (daughter states, daughter momenta, index of the parent row)."""
    out_state, out_momentum, out_parent = [], [], []
    for parent_id in np.unique(state):
        rows = np.flatnonzero(state == parent_id)
        parent = states[parent_id]
        ratios = np.asarray([r for r, _ in parent.decays])
        choice = rng.choice(len(ratios), size=rows.size, p=ratios / ratios.sum())
        for channel, (_, products) in enumerate(parent.decays):
            selected = rows[choice == channel]
            if selected.size == 0:
                continue
            masses = tuple(states[p].mass for p in products)
            if len(products) == 2:
                daughters = _decay_two_body(momentum[selected], masses, parent.mass, rng)
            else:
                daughters = _decay_three_body(momentum[selected], masses, parent.mass, rng)
            for product, daughter in zip(products, daughters):
                out_state.append(np.full(selected.size, product))
                out_momentum.append(daughter)
                out_parent.append(selected)
    return np.concatenate(out_state), np.concatenate(out_momentum), np.concatenate(out_parent)


def rambo(total_energy: float, masses: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Flat n-body phase space in the rest frame (RAMBO, Kleiss-Stirling-Ellis 1986, with the massive rescaling)."""
    n = masses.size
    cos_theta = rng.uniform(-1.0, 1.0, n)
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    q0 = -np.log(rng.random(n) * rng.random(n))
    sin_theta = np.sqrt(1.0 - cos_theta**2)
    q = np.column_stack((q0, q0 * sin_theta * np.cos(phi), q0 * sin_theta * np.sin(phi), q0 * cos_theta))
    total = q.sum(axis=0)
    mass = math.sqrt(max(total[0] ** 2 - total[1:] @ total[1:], 1.0e-300))
    b = -total[1:] / mass
    gamma = total[0] / mass
    a = 1.0 / (1.0 + gamma)
    x = total_energy / mass
    bq = q[:, 1:] @ b
    p = np.empty_like(q)
    p[:, 0] = x * (gamma * q[:, 0] + bq)
    p[:, 1:] = x * (q[:, 1:] + b[None, :] * (q[:, :1] + a * bq[:, None]))
    # Massive particles: rescale |p| by xi with sum_i sqrt(m_i^2 + xi^2 |p_i|^2) = total energy.
    momentum2 = np.sum(p[:, 1:] ** 2, axis=1)
    xi = 1.0
    for _ in range(60):
        energies = np.sqrt(masses**2 + xi * xi * momentum2)
        f = energies.sum() - total_energy
        df = np.sum(xi * momentum2 / energies)
        xi -= f / df
    p[:, 1:] *= xi
    p[:, 0] = np.sqrt(masses**2 + np.sum(p[:, 1:] ** 2, axis=1))
    return p


def _annihilation_pion_count(sqrt_s: float, total_charge: int, pion_mass: float, rng: np.random.Generator) -> int | None:
    """Pions from a baryon-antibaryon annihilation: Poisson with mean sqrt(s)/0.38 GeV, at least two and at least
    |Q| (Q = 3 for e.g. Delta++ + anti-Delta-); None if they do not fit below sqrt(s)."""
    n_max = int(sqrt_s / pion_mass)
    n = int(np.clip(rng.poisson(sqrt_s / 0.38), 2, max(n_max, 2)))
    n = max(n, abs(total_charge))
    return None if n * pion_mass >= sqrt_s else n


def _pion_charges(total_charge: int, n: int, rng: np.random.Generator) -> list[int]:
    if abs(total_charge) > n:
        raise ValueError(f"{n} pions cannot carry charge {total_charge}")
    charges = [int(np.sign(total_charge))] * abs(total_charge)
    rest = n - len(charges)
    pairs = int(rng.binomial(rest // 2, 2.0 / 3.0)) if rest >= 2 else 0
    charges += [1, -1] * pairs + [0] * (rest - 2 * pairs)
    rng.shuffle(charges)
    return charges


def run_cascade(
    state: np.ndarray,
    momentum: np.ndarray,
    position: np.ndarray,
    formation_time: np.ndarray,
    rng: np.random.Generator,
    settings: CascadeSettings,
    decay_remaining: bool = True,
) -> CascadeResult:
    """Propagate, scatter and decay the hadrons until t_end, then decay what is left."""
    states, mass, baryon, strange, charge, width, unstable, photon, aqm = _species_arrays()
    _, names = hadron_table()
    pion_ids = {1: names["pi+"], 0: names["pi0"], -1: names["pi-"]}
    keep = ~photon[state]
    state, momentum = state[keep].copy(), momentum[keep].copy()
    position, formation_time = position[keep].copy(), formation_time[keep].astype(np.float64).copy()
    decay_time = formation_time + _lifetimes(state, momentum, rng, width, unstable, mass)
    last_time = formation_time.copy()
    t = float(formation_time.min()) if formation_time.size else 0.0
    collisions = annihilations = decays = 0
    max_probability = 0.0
    sigma_unit = 40.0 * MB_TO_FM2 * settings.cross_section_scale
    volume = settings.cell_size**3
    while t < settings.t_end and state.size:
        t_new = t + settings.dt
        # Free streaming of the formed hadrons (a hadron formed inside the step moves from its formation time).
        start = np.maximum(formation_time, t)
        moving = formation_time < t_new
        velocity = momentum[:, 1:] / momentum[:, :1]
        position[moving] += velocity[moving] * (t_new - start[moving])[:, None]

        # Decays in flight.
        decaying = np.flatnonzero(decay_time <= t_new)
        if decaying.size:
            d_state, d_momentum, parent = _decay_once(state[decaying], momentum[decaying], rng, states)
            d_parent = decaying[parent]
            d_state_keep = ~photon[d_state]
            d_state, d_momentum, d_parent = d_state[d_state_keep], d_momentum[d_state_keep], d_parent[d_state_keep]
            d_time = np.maximum(decay_time[d_parent], formation_time[d_parent])
            d_position = position[d_parent] - (momentum[d_parent, 1:] / momentum[d_parent, :1]) * (t_new - d_time)[:, None]
            d_position += (d_momentum[:, 1:] / d_momentum[:, :1]) * (t_new - d_time)[:, None]
            alive = np.ones(state.size, bool)
            alive[decaying] = False
            decays += decaying.size
            state = np.concatenate((state[alive], d_state))
            momentum = np.concatenate((momentum[alive], d_momentum))
            position = np.concatenate((position[alive], d_position))
            formation_time = np.concatenate((formation_time[alive], d_time))
            last_time = np.concatenate((last_time[alive], d_time))
            decay_time = np.concatenate((decay_time[alive], d_time + _lifetimes(d_state, d_momentum, rng, width, unstable, mass)))

        # Collisions among formed hadrons (stochastic criterion in randomly shifted cells).
        if settings.cross_section_scale > 0.0:
            active = np.flatnonzero(formation_time < t_new)
            offset = rng.uniform(0.0, settings.cell_size, 3)
            index = np.floor((position[active] + offset) / settings.cell_size).astype(np.int64) + 50000
            key = (index[:, 0] * 100003 + index[:, 1]) * 100003 + index[:, 2]
            order = np.argsort(key, kind="stable")
            sorted_key = key[order]
            boundaries = np.flatnonzero(np.diff(sorted_key)) + 1
            group_start = np.concatenate(([0], boundaries))
            group_size = np.diff(np.concatenate((group_start, [sorted_key.size])))
            start_of = np.repeat(group_start, group_size)
            size_of = np.repeat(group_size, group_size)
            rank = np.arange(sorted_key.size) - start_of
            partners = size_of - rank - 1
            total = int(partners.sum())
            if total:
                first_sorted = np.repeat(np.arange(sorted_key.size), partners)
                offsets = np.arange(total) - np.repeat(np.cumsum(partners) - partners, partners)
                second_sorted = first_sorted + 1 + offsets
                i = active[order[first_sorted]]
                j = active[order[second_sorted]]
                pi_, pj = momentum[i], momentum[j]
                dot = pi_[:, 0] * pj[:, 0] - np.sum(pi_[:, 1:] * pj[:, 1:], axis=1)
                mi, mj = mass[state[i]], mass[state[j]]
                v_rel = np.sqrt(np.maximum(dot * dot - (mi * mj) ** 2, 0.0)) / (pi_[:, 0] * pj[:, 0])
                sigma = sigma_unit * aqm[state[i]] * aqm[state[j]]
                sigma_ann = np.zeros(i.size)
                if settings.annihilation:
                    pair = (baryon[state[i]] * baryon[state[j]] == -1) & (strange[state[i]] == 0) & (strange[state[j]] == 0)
                    if np.any(pair):
                        # p_lab of one baryon in the rest frame of the other.
                        p_lab = np.sqrt(np.maximum((dot[pair] / mj[pair]) ** 2 - mi[pair] ** 2, 1.0e-12))
                        sigma_ann[pair] = np.minimum(50.0 * p_lab**-0.6, 150.0) * MB_TO_FM2 * settings.cross_section_scale
                        sigma = sigma + sigma_ann
                probability = v_rel * sigma * settings.dt / (settings.n_test * volume)
                if probability.size:
                    max_probability = max(max_probability, float(probability.max()))
                hit = np.flatnonzero(rng.random(i.size) < probability)
                if hit.size:
                    # Every accepted pair collides (independent pair probabilities). A hadron in several accepted
                    # pairs scatters several times within the step, in random order with updated momenta:
                    # disjoint subsets are processed round by round.
                    hit = hit[rng.permutation(hit.size)]
                    annihilate_hit = rng.random(hit.size) < sigma_ann[hit] / sigma[hit]
                    removed = np.zeros(state.size, bool)
                    new_state, new_momentum, new_position = [], [], []
                    while hit.size:
                        # Greedy disjoint subset: a pair is taken if it is the earliest remaining pair of both hadrons.
                        order = np.arange(hit.size)
                        earliest = np.full(state.size, hit.size)
                        np.minimum.at(earliest, np.concatenate((i[hit], j[hit])), np.concatenate((order, order)))
                        chosen = (earliest[i[hit]] == order) & (earliest[j[hit]] == order)
                        live = chosen & ~removed[i[hit]] & ~removed[j[hit]]
                        elastic = hit[live & ~annihilate_hit]
                        if elastic.size:
                            a, b = i[elastic], j[elastic]
                            total_p = momentum[a] + momentum[b]
                            beta = total_p[:, 1:] / total_p[:, :1]
                            a_cm = boost(momentum[a], -beta)
                            q = np.sqrt(np.sum(a_cm[:, 1:] ** 2, axis=1))
                            cos_theta = rng.uniform(-1.0, 1.0, elastic.size)
                            phi = rng.uniform(0.0, 2.0 * math.pi, elastic.size)
                            sin_theta = np.sqrt(1.0 - cos_theta**2)
                            direction = np.column_stack((sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta))
                            new_a = np.column_stack((a_cm[:, 0], q[:, None] * direction))
                            b_cm_energy = np.sqrt(q**2 + mass[state[b]] ** 2)
                            new_b = np.column_stack((b_cm_energy, -q[:, None] * direction))
                            momentum[a] = boost(new_a, beta)
                            momentum[b] = boost(new_b, beta)
                            last_time[a] = last_time[b] = t_new
                            collisions += elastic.size
                        for k in hit[live & annihilate_hit]:
                            a, b = int(i[k]), int(j[k])
                            total_p = momentum[a] + momentum[b]
                            sqrt_s = math.sqrt(max(total_p[0] ** 2 - total_p[1:] @ total_p[1:], 0.0))
                            total_charge = int(charge[state[a]] + charge[state[b]])
                            n = _annihilation_pion_count(sqrt_s, total_charge, float(mass[pion_ids[1]]), rng)
                            if n is None:
                                continue
                            charges = _pion_charges(total_charge, n, rng)
                            ids = np.asarray([pion_ids[c] for c in charges])
                            rest = rambo(sqrt_s, mass[ids], rng)
                            new_state.append(ids)
                            new_momentum.append(boost(rest, np.tile(total_p[1:] / total_p[0], (n, 1))))
                            new_position.append(np.tile(0.5 * (position[a] + position[b]), (n, 1)))
                            removed[a] = removed[b] = True
                            annihilations += 1
                        hit, annihilate_hit = hit[~chosen], annihilate_hit[~chosen]
                    if new_state:
                        alive = ~removed
                        new_state = np.concatenate(new_state)
                        state = np.concatenate((state[alive], new_state))
                        momentum = np.concatenate((momentum[alive], np.concatenate(new_momentum)))
                        position = np.concatenate((position[alive], np.concatenate(new_position)))
                        formation_time = np.concatenate((formation_time[alive], np.full(new_state.size, t_new)))
                        last_time = np.concatenate((last_time[alive], np.full(new_state.size, t_new)))
                        decay_time = np.concatenate((decay_time[alive], np.full(new_state.size, np.inf)))
        t = t_new

    if decay_remaining and state.size:
        final_state, final_momentum, origin = decay_all(state, momentum, rng)
        hadron = ~photon[final_state]
        state, momentum, origin = final_state[hadron], final_momentum[hadron], origin[hadron]
        position, last_time = position[origin], last_time[origin]
    return CascadeResult(state, momentum, position, last_time, collisions, annihilations, decays,
                         max_probability, settings.n_test)


def observables(result: CascadeResult, psi: dict[int, float], rapidity_window: float = 1.0,
                reference_pt=(0.2, 3.0)) -> dict[str, float]:
    """Midrapidity observables of a cascade result (per physical event, i.e. divided by N_test).

    v_n are taken along the participant planes psi[n] (as ``flow_audit``'s v_n_participant_plane), over charged
    hadrons in the reference pT range; <pT> of charged pi, K and p + pbar (hyperons excluded); dNch/deta at |eta| < 0.5.
    """
    states, mass, baryon, strange, charge, *_ = _species_arrays()
    classes = np.asarray([h.display_class for h in states])
    e, px, py, pz = result.momentum.T
    pt = np.hypot(px, py)
    rapidity = 0.5 * np.log(np.maximum(e + pz, 1e-300) / np.maximum(e - pz, 1e-300))
    p_abs = np.sqrt(pt**2 + pz**2)
    pseudo = 0.5 * np.log(np.maximum(p_abs + pz, 1e-300) / np.maximum(p_abs - pz, 1e-300))
    charged = charge[result.state] != 0
    window = np.abs(rapidity) < rapidity_window
    phi = np.arctan2(py, px)
    reference = charged & window & (pt >= reference_pt[0]) & (pt < reference_pt[1])
    out = {
        "dnch_deta": float(np.count_nonzero(charged & (np.abs(pseudo) < 0.5)) / result.n_test),
        "dn_dy_charged": float(np.count_nonzero(charged & window) / (2.0 * rapidity_window * result.n_test)),
        "collisions_per_hadron": result.collisions * 2.0 / max(result.state.size, 1),
        "annihilations": result.annihilations / result.n_test,
        "max_collision_probability": result.max_probability,
    }
    for n, angle in psi.items():
        out[f"v{n}_participant_plane"] = float(np.mean(np.cos(n * (phi[reference] - angle)))) if np.any(reference) else 0.0
    from hic.blender_event_pipeline import identified_species

    identified = identified_species(result.state)
    for k, name in enumerate(("pion", "kaon", "proton")):
        chosen = window & (identified == k)
        out[f"mean_pt_{name}"] = float(pt[chosen].mean()) if np.any(chosen) else 0.0
        out[f"dn_dy_{name}"] = float(np.count_nonzero(window & (classes[result.state] == k)) / (2.0 * rapidity_window * result.n_test))
    return out
