"""Centrality-binned event ensemble: multiplicity, identified mean pT, v_n{2}, v_n{2}(pT) and eccentricities.

1. Centrality is defined from a Monte Carlo Glauber scan with the same nuclear geometry as the
   hydro events: b is drawn from p(b) ~ b, each configuration is identified by its random seed, and
   events are ranked by the integral of the deposited source, the initial-entropy proxy that the final
   multiplicity follows: 0.5 (1 - alpha) N_part + alpha N_coll for the default two-component source,
   including the per-nucleon weights with --fluctuation-k and the generalized mean with
   --reduced-thickness-p.
2. For each centrality class, the first ``--events-per-class`` configurations of that class are run
   through ``hic.blender_event_pipeline.simulate`` with one global ``--energy-scale``. ``--first-event N``
   skips the first N of them, so a run can be extended (or split across processes) and the parts pooled
   with ``--from-json part1.json part2.json ...``.
3. Flow is measured with two-particle cumulants on the Cooper-Frye pool of each event, excluding
   self-pairs and decay siblings, and with events weighted by their number of pairs:

       v_n{2}^2 = sum_events (pairs . cos n dphi) / sum_events pairs,
       v_n{2}(pT) = <<cos n(phi_pT - phi_ref)>> / v_n{2},

   with jackknife (leave-one-event-out) uncertainties. eps_n{2} = sqrt(<eps_n^2>) uses the
   energy density at tau0 about its centroid.

Usage:
    python -m hic.flow_ensemble --energy-scale 80 --classes 0-5,10-20,20-30,30-40,40-50 \\
        --events-per-class 8 --grid-size 250 --extent 15 --output outputs/flow_ensemble.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from hic import blender_event_pipeline as pipeline

DEFAULT_CLASSES = "0-5,10-20,20-30,30-40,40-50"


def parse_classes(text: str) -> list[tuple[float, float]]:
    classes = []
    for part in text.split(","):
        low, high = (float(v) for v in part.split("-"))
        if not 0.0 <= low < high <= 100.0:
            raise ValueError(f"bad centrality class {part!r}")
        classes.append((low, high))
    return classes


# Pass-through pipeline options of the ensemble, with the values of runs that predate them.
GEOMETRY_OPTIONS = {"nucleon_min_distance": 0.0, "collision_profile": "disc", "radius": 6.38, "skin_depth": 0.535,
                    "nucleus_beta2": 0.0, "nucleus_gamma": 0.0, "nucleus_beta4": 0.0}
HYDRO_OPTIONS = {"tau_initial": 0.1, "eta_over_s_low_slope": 0.0, "eta_kink_temperature": 0.154, "shear_relaxation": 5.0,
                 "second_order": "basic", "zeta_skewness": 0.0}


def pass_through(settings: dict, defaults: dict) -> list[str]:
    options = []
    for key, default in defaults.items():
        if settings.get(key, default) != default:
            options.append(f"--{key.replace('_', '-')}={settings[key]}")
    return options


def initial_condition_options(settings: dict) -> list[str]:
    """Pipeline options for the nucleon configurations, source fluctuations and deposition rule of a run."""
    options = pass_through(settings, GEOMETRY_OPTIONS)
    if settings.get("fluctuation_k", 0.0):
        options += ["--fluctuation-k", str(settings["fluctuation_k"])]
    if settings.get("reduced_thickness_p") is not None:
        options += ["--reduced-thickness-p", str(settings["reduced_thickness_p"])]
    return options


def glauber_scan(event_args: argparse.Namespace, events: int, b_max: float, seed: int) -> list[dict[str, float]]:
    """Glauber configurations keyed by seed, reproducing ``build_event_geometry`` for that seed."""
    b_rng = np.random.default_rng(seed)
    records = []
    configuration_seed = 1000 * seed
    while len(records) < events:
        configuration_seed += 1
        b = float(b_max * math.sqrt(b_rng.random()))  # p(b) ~ b
        rng = np.random.default_rng(configuration_seed)
        a, c, part_a, part_b, collision_x, _ = pipeline.sample_glauber_configuration(event_args, configuration_seed, b, rng)
        n_coll = int(collision_x.size)
        if n_coll == 0:
            continue  # not an inelastic event
        n_part = int(part_a.sum() + part_b.sum())
        fluctuations = pipeline.fluctuation_weights(configuration_seed, event_args.mass_number, n_coll,
                                                    getattr(event_args, "fluctuation_k", 0.0))
        weights = None if fluctuations is None else (
            fluctuations.nucleus_a[part_a], fluctuations.nucleus_b[part_b], fluctuations.collisions)
        # Participant positions as build_event_geometry places them (nucleus A at -b/2, B at +b/2).
        participants_a = (a[part_a, 0], a[part_a, 1] - 0.5 * b)
        participants_b = (c[part_b, 0], c[part_b, 1] + 0.5 * b)
        records.append({
            "seed": configuration_seed,
            "impact_parameter": b,
            "n_part": n_part,
            "n_coll": n_coll,
            "source_proxy": pipeline.source_integral(participants_a, participants_b, weights, n_coll, event_args),
        })
    order = np.argsort([-r["source_proxy"] for r in records], kind="stable")
    for rank, index in enumerate(order):
        records[index]["centrality_percent"] = 100.0 * (rank + 0.5) / len(records)
    return records


def jackknife(values_num: np.ndarray, values_den: np.ndarray, statistic) -> tuple[float, float]:
    """Statistic of sum(num)/sum(den) and its jackknife error over events (axis 0)."""
    full = statistic(values_num.sum(axis=0) / values_den.sum(axis=0))
    count = values_num.shape[0]
    if count < 2:
        return full, float("nan")
    leave_one_out = np.asarray([
        statistic((values_num.sum(axis=0) - values_num[i]) / (values_den.sum(axis=0) - values_den[i]))
        for i in range(count)
    ])
    error = np.sqrt((count - 1) / count * np.sum((leave_one_out - leave_one_out.mean(axis=0)) ** 2, axis=0))
    return full, error


def signed_sqrt(x):
    return np.sign(x) * np.sqrt(np.abs(x))


def summarize_class(events: list[dict]) -> dict[str, object]:
    def mean_and_error(key):
        values = np.asarray([e[key] for e in events], dtype=np.float64)
        error = values.std(ddof=1) / math.sqrt(values.size) if values.size > 1 else float("nan")
        return float(values.mean()), float(error)

    summary: dict[str, object] = {"events": len(events)}
    for key in ("n_part", "n_coll", "impact_parameter", "dnch_deta", "dn_dy_pion", "dn_dy_kaon", "dn_dy_baryon",
                "mean_pt_gev", "mean_pt_charged_pion_gev", "mean_pt_charged_kaon_gev",
                "mean_pt_proton_antiproton_gev", "entropy_flux_through_freezeout"):
        summary[key], summary[f"{key}_error"] = mean_and_error(key)
    flows = [e["flow"] for e in events]
    edges = np.asarray(flows[0]["pt_edges"])
    summary["pt_edges"] = edges.tolist()
    for n in pipeline.FLOW_HARMONICS:
        num = np.asarray([f[f"v{n}_ref_num"] for f in flows], dtype=np.float64)
        den = np.asarray([f[f"v{n}_ref_den"] for f in flows], dtype=np.float64)
        vn, vn_error = jackknife(num, den, signed_sqrt)
        summary[f"v{n}_2"], summary[f"v{n}_2_error"] = float(vn), float(vn_error)
        eps = np.asarray([e[f"eps{n}_participant"] for e in events])
        summary[f"eps{n}_2"] = float(math.sqrt(np.mean(eps**2)))
        summary[f"v{n}_pp"], summary[f"v{n}_pp_error"] = mean_and_error(f"v{n}_participant_plane")
        reference = vn if vn > 0 else float("nan")
        for label in ("charged", "pion", "kaon", "proton"):
            key = f"v{n}_{label}_pt"
            if f"{key}_num" not in flows[0]:
                continue
            bin_num = np.asarray([f[f"{key}_num"] for f in flows], dtype=np.float64)
            bin_den = np.asarray([f[f"{key}_den"] for f in flows], dtype=np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio, ratio_error = jackknife(bin_num, bin_den, lambda x: x)
            summary[key] = (np.asarray(ratio) / reference).tolist()
            summary[f"{key}_error"] = (np.asarray(ratio_error) / reference).tolist()
    centers = 0.5 * (edges[1:] + edges[:-1])
    widths = np.diff(edges)
    for label in ("charged", "pion", "kaon", "proton"):
        spectra = np.asarray([f[f"dn_dy_{label}_pt"] for f in flows], dtype=np.float64) / (2.0 * math.pi * centers * widths)
        summary[f"spectrum_{label}"] = spectra.mean(axis=0).tolist()
        summary[f"spectrum_{label}_error"] = (
            spectra.std(axis=0, ddof=1) / math.sqrt(len(flows)) if len(flows) > 1 else np.full(centers.size, np.nan)
        ).tolist()
    return summary


def run_ensemble(args: argparse.Namespace) -> dict[str, object]:
    base = [
        "--grid-size", str(args.grid_size),
        "--extent", str(args.extent),
        "--energy-scale", f"{args.energy_scale:.10g}",
        "--particles", "1",
        "--candidate-pool", str(args.candidate_pool),
    ]
    if args.cpu:
        base.append("--cpu")
    base += ["--eta-over-s", str(args.eta_over_s), "--zeta-over-s-max", str(args.zeta_over_s_max),
             "--initial-shear", args.initial_shear, "--zeta-peak-temperature", str(args.zeta_peak_temperature),
             "--zeta-width", str(args.zeta_width), "--eta-over-s-slope", str(args.eta_over_s_slope),
             "--nucleon-width", str(args.nucleon_width), "--tau0", str(args.tau0),
             "--freezeout-temperature", str(args.freezeout_temperature), "--bulk-delta-f", args.bulk_delta_f]
    base += initial_condition_options(vars(args)) + pass_through(vars(args), HYDRO_OPTIONS)
    event_args = pipeline.parse_args(base)
    classes = parse_classes(args.classes)
    scan = glauber_scan(event_args, args.glauber_events, args.b_max, args.seed)
    result: dict[str, object] = {
        "description": "Centrality-binned ensemble from hic.flow_ensemble",
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "classes": [],
    }
    started = time.time()
    for low, high in classes:
        members = [r for r in scan if low <= r["centrality_percent"] < high][: args.events_per_class]
        if len(members) < args.events_per_class:
            raise RuntimeError(f"only {len(members)} Glauber events in {low}-{high}%; increase --glauber-events")
        members = members[args.first_event:]
        events = []
        for record in members:
            event = pipeline.parse_args(base + ["--seed", str(record["seed"]), "--impact-parameter", f"{record['impact_parameter']:.10g}"])
            outcome = pipeline.simulate(event, verbose=False)
            audit = outcome.audit
            if outcome.geometry.n_part != record["n_part"]:
                raise RuntimeError("hydro event does not reproduce the Glauber scan geometry")
            entry = {**record, **{k: v for k, v in audit.items() if isinstance(v, (int, float, bool))}}
            entry["flow"] = {k: np.asarray(v).tolist() for k, v in outcome.particles.flow.items()}
            if args.afterburner:
                entry.update(afterburner_observables(args, event, outcome, record["seed"]))
            events.append(entry)
            print(
                f"  {low:g}-{high:g}%: seed {record['seed']} b={record['impact_parameter']:.2f} Npart={record['n_part']} "
                f"dNch/deta={audit['dnch_deta']:.1f} v2{{2}}^ev={audit['v2_two_particle']:.4f} "
                f"audit={'ok' if audit['passed'] else 'FAILED'} ({time.time() - started:.0f}s)",
                flush=True,
            )
        result["classes"].append({"summary": summarize_events(events, low, high), "events": events})
    return result


def afterburner_observables(args: argparse.Namespace, event: argparse.Namespace, outcome, seed: int) -> dict[str, float]:
    """Hadronic cascade on the event's surface, with the cross sections on and off (same primaries)."""
    from hic import hadronic_cascade

    planes = pipeline.participant_eccentricities(outcome.hydro.energy_density[0], outcome.axis)
    psi = {n: planes[n][1] for n in pipeline.FLOW_HARMONICS}
    entry: dict[str, float] = {}
    for label, scale in (("cascade", args.cross_section_scale), ("no_cascade", 0.0)):
        settings = hadronic_cascade.CascadeSettings(n_test=args.test_particles, cross_section_scale=scale,
                                                    annihilation=not args.no_annihilation)
        rng = np.random.default_rng(seed + 7919)  # identical primaries for both runs
        primaries = hadronic_cascade.sample_primaries(event, outcome.surface, rng, settings)
        result = hadronic_cascade.run_cascade(*primaries, rng, settings)
        for key, value in hadronic_cascade.observables(result, psi).items():
            entry[f"{label}_{key}"] = value
    return entry


def summarize_afterburner(events: list[dict]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for label in ("cascade", "no_cascade"):
        for n in pipeline.FLOW_HARMONICS:
            values = np.asarray([e[f"{label}_v{n}_participant_plane"] for e in events])
            summary[f"{label}_v{n}_rms"] = float(np.sqrt(np.mean(values**2)))
        for key in ("dnch_deta", "mean_pt_pion", "mean_pt_kaon", "mean_pt_proton", "dn_dy_pion", "dn_dy_kaon",
                    "dn_dy_proton", "collisions_per_hadron", "annihilations"):
            summary[f"{label}_{key}"] = float(np.mean([e[f"{label}_{key}"] for e in events]))
    for n in pipeline.FLOW_HARMONICS:
        on = np.asarray([e[f"cascade_v{n}_participant_plane"] for e in events])
        off = np.asarray([e[f"no_cascade_v{n}_participant_plane"] for e in events])
        summary[f"cascade_v{n}_ratio"] = float(np.sum(on) / np.sum(off)) if abs(np.sum(off)) > 0 else float("nan")
    for key in ("dnch_deta", "mean_pt_pion", "mean_pt_kaon", "mean_pt_proton", "dn_dy_proton"):
        summary[f"cascade_{key}_ratio"] = summary[f"cascade_{key}"] / max(summary[f"no_cascade_{key}"], 1.0e-300)
    return summary


def summarize_events(events: list[dict], low: float, high: float) -> dict[str, object]:
    """Class summary from the events that passed the physics audit; failures are listed, not averaged."""
    passed = [e for e in events if e["passed"]]
    if not passed:
        raise RuntimeError(f"no event in {low:g}-{high:g}% passed the physics audit")
    summary = summarize_class(passed)
    if "cascade_dnch_deta" in passed[0]:
        summary.update(summarize_afterburner(passed))
    summary.update({
        "centrality_low": low,
        "centrality_high": high,
        "failed_audits": [e["seed"] for e in events if not e["passed"]],
        "failed_entropy_flux_ratio": [e["entropy_flux_ratio"] for e in events if not e["passed"]],
    })
    return summary


# Settings that must agree for runs to be merged, with the defaults of runs that predate a setting.
MERGE_SETTINGS = {
    "energy_scale": None, "glauber_events": None, "b_max": None, "seed": None, "grid_size": None, "extent": None,
    "candidate_pool": None, "eta_over_s": None, "zeta_over_s_max": None, "eta_over_s_slope": 0.0,
    "initial_shear": None, "zeta_peak_temperature": None, "zeta_width": None, "nucleon_width": 0.45, "tau0": 0.6,
    "fluctuation_k": 0.0, "reduced_thickness_p": None, "afterburner": False, "test_particles": 8,
    "cross_section_scale": 1.0, "no_annihilation": False, "freezeout_temperature": 0.145, "bulk_delta_f": "ce",
    **GEOMETRY_OPTIONS, **HYDRO_OPTIONS,
}


def merge_runs(results: list[dict[str, object]]) -> dict[str, object]:
    """Pool the events of runs with the same settings class by class (an ensemble extended with --first-event)."""
    def setting(result, key):
        return result["settings"].get(key, MERGE_SETTINGS[key])

    for other in results[1:]:
        for key in MERGE_SETTINGS:
            if setting(other, key) != setting(results[0], key):
                raise ValueError(f"runs differ in {key}: {setting(results[0], key)} vs {setting(other, key)}")
    pooled: dict[tuple[float, float], list[dict]] = {}
    for result in results:
        for entry in result["classes"]:
            key = (entry["summary"]["centrality_low"], entry["summary"]["centrality_high"])
            pooled.setdefault(key, []).extend(entry["events"])
    classes = []
    for (low, high), events in sorted(pooled.items()):
        seeds = [e["seed"] for e in events]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"an event appears twice in {low:g}-{high:g}%")
        events = sorted(events, key=lambda e: e["seed"])  # scan order
        classes.append({"summary": {"centrality_low": low, "centrality_high": high}, "events": events})
    settings = {**results[0]["settings"], **{k: setting(results[0], k) for k in MERGE_SETTINGS}}
    settings.update(classes=",".join(f"{low:g}-{high:g}" for (low, high) in sorted(pooled)), first_event=0,
                    events_per_class=min(len(c["events"]) for c in classes))
    return {"description": results[0]["description"], "settings": settings, "classes": classes}


def resummarize(result: dict[str, object]) -> dict[str, object]:
    for entry in result["classes"]:
        old = entry["summary"]
        entry["summary"] = summarize_events(entry["events"], old["centrality_low"], old["centrality_high"])
    return result


def source_eccentricities(event_args: argparse.Namespace, records: list[dict], grid_size: int = 120) -> np.ndarray:
    """eps_2 and eps_3 of the deposited Glauber source (before free streaming) for each scan record."""
    import torch

    from hic.blender_event_pipeline import build_event_geometry, make_grid, participant_eccentricities

    torch.set_grad_enabled(False)
    xx, yy, _ = make_grid(grid_size, event_args.extent, torch.device("cpu"))
    axis = np.linspace(-event_args.extent, event_args.extent, grid_size)
    values = []
    for record in records:
        args = argparse.Namespace(**{**vars(event_args), "seed": record["seed"], "impact_parameter": record["impact_parameter"]})
        geometry = build_event_geometry(args, xx, yy, np.random.default_rng(record["seed"]))
        planes = participant_eccentricities(geometry.source.cpu().numpy(), axis)
        values.append([planes[n][0] for n in pipeline.FLOW_HARMONICS])
    return np.asarray(values)


def add_geometry_correction(result: dict[str, object], population_events: int) -> dict[str, object]:
    """Correct each class's v_n{2} for the eccentricity of its small hydro sample.

    With a few hydro events per class, eps_n{2} of the sample can differ from that of the class by tens
    of percent. Because v_n{2}/eps_n{2} is nearly constant within a class, the source eccentricity of
    the whole class (cheap Glauber events) serves as a control variate:
        v_n{2}_corrected = v_n{2} x eps_n{2}(class) / eps_n{2}(sample),
    with both eccentricities computed the same way, from the deposited source. Its uncertainty is a
    jackknife that leaves each event out of v_n{2} and eps_n{2}(sample) together (their correlation is
    what reduces the variance), combined with the sampling error of eps_n{2}(class).
    """
    settings = result["settings"]
    # Runs that predate --nucleon-width used the pipeline default (0.45 fm).
    event_args = pipeline.parse_args(["--grid-size", str(settings["grid_size"]), "--extent", str(settings["extent"]), "--cpu",
                                      "--nucleon-width", str(settings.get("nucleon_width", 0.45))]
                                     + initial_condition_options(settings))
    scan = glauber_scan(event_args, settings["glauber_events"], settings["b_max"], settings["seed"])
    for entry in result["classes"]:
        summary = entry["summary"]
        low, high = summary["centrality_low"], summary["centrality_high"]
        population = [r for r in scan if low <= r["centrality_percent"] < high][:population_events]
        passed = [e for e in entry["events"] if e["passed"]]
        sample_seeds = {e["seed"] for e in passed}
        sample = [r for r in scan if r["seed"] in sample_seeds]
        eps_population = source_eccentricities(event_args, population)
        eps_sample = source_eccentricities(event_args, sample)
        eps_by_seed = {r["seed"]: row for r, row in zip(sample, eps_sample)}
        eps_events = np.asarray([eps_by_seed[e["seed"]] for e in passed])
        for index, n in enumerate(pipeline.FLOW_HARMONICS):
            pop = float(np.sqrt(np.mean(eps_population[:, index] ** 2)))
            smp = float(np.sqrt(np.mean(eps_sample[:, index] ** 2)))
            summary[f"eps{n}_2_population_source"] = pop
            summary[f"eps{n}_2_sample_source"] = smp
            summary[f"v{n}_2_geometry_corrected"] = summary[f"v{n}_2"] * pop / smp
            num = np.column_stack(([e["flow"][f"v{n}_ref_num"] for e in passed], eps_events[:, index] ** 2))
            den = np.column_stack(([e["flow"][f"v{n}_ref_den"] for e in passed], np.ones(len(passed))))
            corrected, jackknife_error = jackknife(num, den, lambda x: signed_sqrt(x[0]) * pop / math.sqrt(x[1]))
            squares = eps_population[:, index] ** 2  # rms of N samples: relative error 0.5 sd(x^2) / mean(x^2) / sqrt(N)
            population_error = 0.5 * squares.std(ddof=1) / squares.mean() / math.sqrt(squares.size) * abs(float(corrected))
            summary[f"v{n}_2_geometry_corrected_error"] = float(math.hypot(jackknife_error, population_error))
        summary["population_events"] = len(population)
    return result


def write_summary_csv(result: dict[str, object], path: Path) -> None:
    keys = ["centrality_low", "centrality_high", "events", "n_part", "dnch_deta", "dnch_deta_error",
            "mean_pt_charged_pion_gev", "mean_pt_charged_kaon_gev", "mean_pt_proton_antiproton_gev",
            "eps2_2", "v2_2", "v2_2_error", "eps3_2", "v3_2", "v3_2_error", "v2_pp", "v3_pp",
            "eps2_2_population_source", "eps2_2_sample_source", "v2_2_geometry_corrected", "v2_2_geometry_corrected_error",
            "eps3_2_population_source", "eps3_2_sample_source", "v3_2_geometry_corrected", "v3_2_geometry_corrected_error"]
    first = result["classes"][0]["summary"]
    keys += sorted(k for k, v in first.items() if k.startswith(("cascade_", "no_cascade_")) and isinstance(v, float))
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(keys)
        for entry in result["classes"]:
            writer.writerow([entry["summary"].get(k, "") for k in keys])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--energy-scale", type=float, default=None, help="Global normalization (see calibrate_normalization).")
    parser.add_argument("--from-json", type=Path, nargs="+", default=None,
                        help="Recompute class summaries of an existing run; several runs with the same settings are pooled.")
    parser.add_argument(
        "--population-events", type=int, default=300,
        help="Glauber events per class for the eccentricity correction (0 disables it).",
    )
    parser.add_argument("--classes", default=DEFAULT_CLASSES, help="Comma-separated centrality classes in percent.")
    parser.add_argument("--events-per-class", type=int, default=8)
    parser.add_argument("--first-event", type=int, default=0,
                        help="Skip the first N events of each class (run events N..events-per-class-1) to extend an earlier run.")
    parser.add_argument("--glauber-events", type=int, default=4000, help="Glauber configurations for the centrality scan.")
    parser.add_argument("--b-max", type=float, default=20.0, help="fm")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--grid-size", type=int, default=250, help="Transverse cells (dx <= 0.12 fm is needed for converged v2).")
    parser.add_argument("--extent", type=float, default=15.0, help="Transverse half-width in fm.")
    parser.add_argument("--candidate-pool", type=int, default=80000, help="Cooper-Frye pool per event.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--eta-over-s", type=float, default=0.0, help="Shear viscosity (0: ideal fluid).")
    parser.add_argument("--zeta-over-s-max", type=float, default=0.0, help="Peak bulk viscosity (0: none).")
    parser.add_argument("--eta-over-s-slope", type=float, default=0.0, help="d(eta/s)/dT above the kink (1/GeV).")
    parser.add_argument("--eta-over-s-low-slope", type=float, default=0.0, help="d(eta/s)/dT below the kink (1/GeV).")
    parser.add_argument("--eta-kink-temperature", type=float, default=0.154, help="GeV")
    parser.add_argument("--shear-relaxation", type=float, default=5.0, help="b_pi in T tau_pi = b_pi eta/s.")
    parser.add_argument("--second-order", choices=("basic", "dnmr"), default="basic", help="Second-order couplings kept in the hydro.")
    parser.add_argument("--initial-shear", choices=("ns", "zero", "free-streaming"), default="ns")
    parser.add_argument("--nucleon-width", type=float, default=0.45, help="Gaussian width of the deposited nucleons (fm).")
    parser.add_argument("--nucleon-min-distance", type=float, default=0.0, help="Minimum nucleon separation in a nucleus (fm).")
    parser.add_argument("--collision-profile", choices=("disc", "gaussian"), default="disc", help="Nucleon-nucleon overlap.")
    parser.add_argument("--radius", type=float, default=6.38, help="Woods-Saxon half-density radius (fm).")
    parser.add_argument("--skin-depth", type=float, default=0.535, help="Woods-Saxon diffuseness (fm).")
    parser.add_argument("--nucleus-beta2", type=float, default=0.0, help="Quadrupole deformation of the nuclei (0: spherical).")
    parser.add_argument("--nucleus-gamma", type=float, default=0.0, help="Triaxiality in degrees (0: prolate, 60: oblate).")
    parser.add_argument("--nucleus-beta4", type=float, default=0.0, help="Hexadecapole deformation of the nuclei.")
    parser.add_argument("--tau-initial", type=float, default=0.1, help="Start of free streaming (fm/c).")
    parser.add_argument("--tau0", type=float, default=0.6, help="End of free streaming / start of hydro (fm/c).")
    parser.add_argument("--fluctuation-k", type=float, default=0.0,
                        help="Gamma shape of per-nucleon source weights (variance 1/k; 0: none). Also enters the centrality ranking.")
    parser.add_argument("--reduced-thickness-p", type=float, default=None,
                        help="Deposit the TRENTo generalized mean of order p of the participant thicknesses (0: sqrt(T_A T_B)).")
    parser.add_argument("--zeta-peak-temperature", type=float, default=0.165, help="GeV")
    parser.add_argument("--zeta-width", type=float, default=0.03, help="GeV")
    parser.add_argument("--zeta-skewness", type=float, default=0.0, help="Asymmetry of the bulk peak (positive: wider above).")
    parser.add_argument("--freezeout-temperature", type=float, default=0.145,
                        help="Particlization (switching) temperature in GeV; the afterburner starts from this surface.")
    parser.add_argument("--bulk-delta-f", choices=("ce", "rescaled", "none"), default="ce",
                        help="Bulk correction at particlization (see hic.blender_event_pipeline --bulk-delta-f).")
    parser.add_argument("--afterburner", action="store_true",
                        help="Also run the hadronic cascade (hic.hadronic_cascade) on each surface, with and without collisions.")
    parser.add_argument("--test-particles", type=int, default=8, help="Cascade test particles per hadron.")
    parser.add_argument("--cross-section-scale", type=float, default=1.0, help="Scale of the cascade cross sections.")
    parser.add_argument("--no-annihilation", action="store_true", help="Cascade without baryon-antibaryon annihilation.")
    parser.add_argument("--output", type=Path, default=Path("outputs/flow_ensemble.json"))
    args = parser.parse_args()

    if args.from_json is not None:
        result = resummarize(merge_runs([json.loads(path.read_text()) for path in args.from_json]))
    else:
        if args.energy_scale is None:
            parser.error("--energy-scale is required (unless --from-json)")
        if not 0 <= args.first_event < args.events_per_class:
            parser.error("--first-event must be in [0, --events-per-class)")
        print(f"Glauber scan: {args.glauber_events} events; classes {args.classes}; {args.events_per_class} hydro events each")
        result = run_ensemble(args)
    if args.population_events > 0:
        result = add_geometry_correction(result, args.population_events)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="ascii")
    write_summary_csv(result, args.output.with_suffix(".csv"))
    for entry in result["classes"]:
        s = entry["summary"]
        print(
            f"{s['centrality_low']:g}-{s['centrality_high']:g}%: Npart={s['n_part']:.0f} dNch/deta={s['dnch_deta']:.0f} "
            f"v2{{2}}={s['v2_2']:.4f}+-{s['v2_2_error']:.4f} v3{{2}}={s['v3_2']:.4f}+-{s['v3_2_error']:.4f} "
            f"eps2{{2}}={s['eps2_2']:.3f} eps3{{2}}={s['eps3_2']:.3f} "
            + (f"v2{{2}}_corr={s['v2_2_geometry_corrected']:.4f} " if "v2_2_geometry_corrected" in s else "")
            + 
            f"({s['events']} events; failed audits {s['failed_audits']})"
        )
    print(f"Saved {args.output} and {args.output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
