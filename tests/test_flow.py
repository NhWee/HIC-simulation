"""Flow estimators, participant planes, centrality scan and the ensemble driver (ROADMAP P1-2)."""
import math

import numpy as np
import pytest

import hic.blender_event_pipeline as pipeline
from hic import flow_ensemble


def synthetic_decaying_pool(v2: float, parents: int, opening: float, rng):
    """Parents with dN/dphi ~ 1 + 2 v2 cos 2phi, each splitting into two strongly correlated daughters."""
    phi = rng.uniform(0.0, 2.0 * math.pi, 4 * parents)
    keep = rng.uniform(0.0, 1.0 + 2.0 * v2, phi.size) < 1.0 + 2.0 * v2 * np.cos(2.0 * phi)
    phi = phi[keep][:parents]
    half = rng.uniform(0.0, opening, phi.size)
    daughters = np.concatenate((phi + half, phi - half))
    parent = np.concatenate((np.arange(phi.size), np.arange(phi.size)))
    weight = rng.uniform(0.5, 1.5, phi.size)[parent]  # importance weight shared by siblings
    # Single-daughter flow: v2 <cos 2a> with a uniform in [0, opening].
    expected = v2 * math.sin(2.0 * opening) / (2.0 * opening)
    return weight, daughters, parent, phi.size, expected


def test_pair_sum_is_unbiased_with_flow_and_decays():
    rng = np.random.default_rng(4)
    weight, phi, parent, groups, expected = synthetic_decaying_pool(0.10, 60000, 0.6, rng)
    everything = np.ones(phi.size, dtype=bool)
    num, den = pipeline.pair_sum(weight, np.exp(2j * phi), parent, groups, everything, everything)
    assert math.sqrt(num / den) == pytest.approx(expected, rel=0.03)


def test_pair_sum_removes_sibling_nonflow():
    # No flow at all, but each parent yields ten nearly collinear daughters (pure nonflow). The naive
    # estimator (self-pairs removed only) is biased by the sibling pairs, ~ (d - 1)/(d N) <cos 2 dphi>;
    # the parent-grouped estimator averages to zero.
    rng = np.random.default_rng(8)
    parents, daughters, spread, repeats = 2000, 10, 0.1, 40
    corrected, naive = [], []
    for _ in range(repeats):
        phi_parent = rng.uniform(0.0, 2.0 * math.pi, parents)
        parent = np.repeat(np.arange(parents), daughters)
        phi = phi_parent[parent] + rng.normal(0.0, spread, parent.size)
        weight = np.ones(parent.size)
        everything = np.ones(phi.size, dtype=bool)
        num, den = pipeline.pair_sum(weight, np.exp(2j * phi), parent, parents, everything, everything)
        naive_num, naive_den = pipeline.pair_sum(
            weight, np.exp(2j * phi), np.arange(phi.size), phi.size, everything, everything
        )
        corrected.append(num / den)
        naive.append(naive_num / naive_den)
    corrected, naive = np.asarray(corrected), np.asarray(naive)
    bias = (daughters - 1) / (daughters * parents) * math.exp(-4.0 * spread**2)  # <cos 2(d1 - d2)>, Gaussian
    assert abs(corrected.mean()) < 4.0 * corrected.std(ddof=1) / math.sqrt(repeats)
    assert (naive - corrected).mean() == pytest.approx(bias, rel=0.1)


def test_participant_eccentricity_of_an_elliptic_gaussian():
    axis = np.linspace(-25.0, 25.0, 501)  # wide enough that r^2 moments are not truncated
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    sx, sy = 3.0, 2.0
    density = np.exp(-((xx - 0.7) ** 2) / (2 * sx**2) - ((yy + 0.4) ** 2) / (2 * sy**2))  # off-centre
    planes = pipeline.participant_eccentricities(density, axis)
    eps2, psi2 = planes[2]
    assert eps2 == pytest.approx((sx**2 - sy**2) / (sx**2 + sy**2), rel=1.0e-3)
    # The short axis (y) is the participant plane: flow develops along it.
    assert math.cos(2.0 * (psi2 - math.pi / 2)) == pytest.approx(1.0, abs=1.0e-6)
    assert planes[3][0] < 1.0e-6  # no triangularity


def test_glauber_scan_orders_centrality_and_reproduces_event_geometry():
    event_args = pipeline.parse_args(["--cpu", "--grid-size", "40"])
    scan = flow_ensemble.glauber_scan(event_args, 300, 20.0, seed=3)
    by_centrality = sorted(scan, key=lambda r: r["centrality_percent"])
    proxies = [r["source_proxy"] for r in by_centrality]
    assert proxies == sorted(proxies, reverse=True)
    central = np.mean([r["impact_parameter"] for r in by_centrality[:30]])
    peripheral = np.mean([r["impact_parameter"] for r in by_centrality[-30:]])
    assert central < 4.0 < 10.0 < peripheral
    record = by_centrality[40]
    args = pipeline.parse_args(["--cpu", "--grid-size", "40", "--seed", str(record["seed"]),
                                "--impact-parameter", f"{record['impact_parameter']:.10g}"])
    import torch
    xx, yy, _ = pipeline.make_grid(args.grid_size, args.extent, torch.device("cpu"))
    geometry = pipeline.build_event_geometry(args, xx, yy, np.random.default_rng(args.seed))
    assert (geometry.n_part, geometry.n_coll) == (record["n_part"], record["n_coll"])


def test_fluctuation_weights_are_reproducible_gamma_weights():
    first = pipeline.fluctuation_weights(41, 20000, 7, 2.0)
    again = pipeline.fluctuation_weights(41, 20000, 900, 2.0)
    # Same seed, same nucleon weights, whatever the number of collisions.
    assert np.array_equal(first.nucleus_a, again.nucleus_a) and np.array_equal(first.nucleus_b, again.nucleus_b)
    assert first.collisions.size == 7 and np.array_equal(first.collisions, again.collisions[:7])
    weights = np.concatenate((first.nucleus_a, first.nucleus_b))
    assert weights.mean() == pytest.approx(1.0, abs=0.02)
    assert weights.var() == pytest.approx(0.5, rel=0.05)  # 1 / k
    assert pipeline.fluctuation_weights(41, 197, 7, 0.0) is None


def test_reduced_thickness_of_order_one_is_the_wounded_nucleon_source():
    import torch

    xx, yy, _ = pipeline.make_grid(50, 6.0, torch.device("cpu"))
    rng = np.random.default_rng(5)
    part_a, part_b = tuple(rng.normal(-0.5, 1.5, (2, 12))), tuple(rng.normal(0.5, 1.5, (2, 9)))
    weights = (rng.gamma(1.0, 1.0, 12), rng.gamma(1.0, 1.0, 9), np.empty(0))
    wounded = pipeline.deposit_source(xx, yy, part_a, part_b, (np.empty(0), np.empty(0)), weights,
                                      pipeline.parse_args(["--binary-fraction", "0"]))
    p1 = pipeline.deposit_source(xx, yy, part_a, part_b, (np.empty(0), np.empty(0)), weights,
                                 pipeline.parse_args(["--reduced-thickness-p", "1"]))
    assert torch.allclose(wounded, p1, atol=1.0e-6)
    p0 = pipeline.deposit_source(xx, yy, part_a, part_b, (np.empty(0), np.empty(0)), weights,
                                 pipeline.parse_args(["--reduced-thickness-p", "0"]))
    assert bool((p0 <= p1 + 1.0e-6).all())  # geometric mean <= arithmetic mean


@pytest.mark.parametrize("options", [["--fluctuation-k", "1"], ["--reduced-thickness-p", "0"],
                                     ["--reduced-thickness-p", "0", "--fluctuation-k", "1"],
                                     ["--reduced-thickness-p", "0.25", "--fluctuation-k", "1", "--nucleon-width", "1.0",
                                      "--nucleon-constituents", "3", "--constituent-width", "0.4"],
                                     ["--nucleon-width", "0.8", "--nucleon-constituents", "2", "--fluctuation-k", "2"]])
def test_centrality_follows_the_integral_of_the_fluctuating_source(options):
    """The scan must rank events by the source the hydro event actually deposits."""
    import torch

    event_args = pipeline.parse_args(["--cpu", "--grid-size", "40"] + options)
    scan = flow_ensemble.glauber_scan(event_args, 300, 20.0, seed=3)
    plain = flow_ensemble.glauber_scan(pipeline.parse_args(["--cpu", "--grid-size", "40"]), 300, 20.0, seed=3)
    assert [r["seed"] for r in scan] == [r["seed"] for r in plain]  # same configurations, new ranking
    assert [r["centrality_percent"] for r in scan] != [r["centrality_percent"] for r in plain]
    xx, yy, dx = pipeline.make_grid(121, 15.0, torch.device("cpu"))
    for record in sorted(scan, key=lambda r: r["centrality_percent"])[10:200:60]:
        args = pipeline.parse_args(["--cpu", "--energy-scale", "40", "--seed", str(record["seed"]),
                                    "--impact-parameter", f"{record['impact_parameter']:.10g}"] + options)
        geometry = pipeline.build_event_geometry(args, xx, yy, np.random.default_rng(args.seed))
        assert geometry.n_part == record["n_part"]
        assert float(geometry.source.sum()) * dx * dx == pytest.approx(record["source_proxy"], rel=0.01)


def test_constituents_keep_the_mean_nucleon_and_its_weight():
    """n constituents of width v scattered by sqrt(w^2 - v^2): same nucleon weight, same mean profile of width w."""
    args = pipeline.parse_args(["--mass-number", "20000", "--fluctuation-k", "1", "--nucleon-width", "1.0",
                                "--nucleon-constituents", "3", "--constituent-width", "0.4"])
    nucleus = np.zeros((20000, 3))
    everyone = np.ones(20000, dtype=bool)
    (x, y), points_b, (weight_a, weight_b, _) = pipeline.participant_deposits(args, 5, 4.0, nucleus, nucleus, everyone, everyone, 1)
    assert x.size == weight_a.size == 60000 and pipeline.participant_width(args) == 0.4
    nucleon_weights = pipeline.fluctuation_weights(5, 20000, 1, 1.0)
    assert np.allclose(weight_a.reshape(-1, 3).sum(axis=1), nucleon_weights.nucleus_a)
    assert np.allclose(weight_b.reshape(-1, 3).sum(axis=1), nucleon_weights.nucleus_b)
    assert (x.mean(), y.mean(), points_b[1].mean()) == pytest.approx((0.0, -2.0, 2.0), abs=0.02)
    assert (x.var() + 0.4**2, y.var() + 0.4**2) == pytest.approx((1.0, 1.0), rel=0.02)
    assert not np.allclose(x, points_b[0])  # the two nuclei have their own constituents


def test_constituents_change_the_deposit_and_not_the_collisions():
    import torch

    common = ["--cpu", "--energy-scale", "40", "--seed", "19", "--impact-parameter", "7", "--nucleon-width", "0.9",
              "--collision-profile", "gaussian", "--reduced-thickness-p", "0", "--fluctuation-k", "1"]
    xx, yy, _ = pipeline.make_grid(150, 14.0, torch.device("cpu"))
    smooth, lumpy, nearly_smooth = (
        pipeline.build_event_geometry(pipeline.parse_args(common + extra), xx, yy, np.random.default_rng(19))
        for extra in ([], ["--nucleon-constituents", "3"], ["--nucleon-constituents", "3", "--constituent-width", "0.89999"]))
    assert np.array_equal(smooth.collision_centers, lumpy.collision_centers) and smooth.n_part == lumpy.n_part
    assert float((lumpy.source - smooth.source).abs().max()) > 0.1 * float(smooth.source.max())
    assert torch.allclose(nearly_smooth.source, smooth.source, atol=0.01 * float(smooth.source.max()))


def test_constituents_wider_than_the_nucleon_are_rejected():
    with pytest.raises(SystemExit, match="constituent-width"):
        pipeline.validate_args(pipeline.parse_args(["--nucleon-width", "0.5", "--nucleon-constituents", "3", "--constituent-width", "0.5"]))


def test_jackknife_of_a_ratio_of_sums():
    num = np.asarray([1.0, 2.0, 3.0, 4.0])
    den = np.ones(4)
    value, error = flow_ensemble.jackknife(num, den, lambda x: x)
    assert value == pytest.approx(2.5)
    assert error == pytest.approx(np.std(num, ddof=1) / 2.0)


def test_global_energy_scale_ties_multiplicity_to_geometry():
    common = ["--cpu", "--grid-size", "60", "--extent", "14", "--energy-scale", "80", "--particles", "1",
              "--candidate-pool", "40000", "--seed", "11"]
    central = pipeline.simulate(pipeline.parse_args(common + ["--impact-parameter", "2.0"]), verbose=False).audit
    peripheral = pipeline.simulate(pipeline.parse_args(common + ["--impact-parameter", "9.0"]), verbose=False).audit
    assert central["passed"] and peripheral["passed"]
    assert central["dnch_deta"] > 3.0 * peripheral["dnch_deta"]
    assert central["eps2_participant"] < peripheral["eps2_participant"]


def test_ensemble_driver_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["flow_ensemble", "--energy-scale", "80", "--classes", "0-10,30-50", "--events-per-class", "2",
         "--glauber-events", "200", "--grid-size", "50", "--extent", "14", "--candidate-pool", "30000",
         "--population-events", "20", "--cpu", "--output", str(tmp_path / "ensemble.json")],
    )
    flow_ensemble.main()
    import json
    result = json.loads((tmp_path / "ensemble.json").read_text())
    central, peripheral = (c["summary"] for c in result["classes"])
    assert central["dnch_deta"] > peripheral["dnch_deta"]
    assert central["n_part"] > peripheral["n_part"]
    assert peripheral["eps2_2"] > central["eps2_2"]
    for summary in (central, peripheral):
        assert np.isfinite(summary["v2_2"]) and summary["v2_2"] > 0.0
        assert len(summary["v2_charged_pt"]) == len(summary["pt_edges"]) - 1
    assert (tmp_path / "ensemble.csv").exists()
    for summary in (central, peripheral):
        ratio = summary["eps2_2_population_source"] / summary["eps2_2_sample_source"]
        assert summary["v2_2_geometry_corrected"] == pytest.approx(summary["v2_2"] * ratio)


def test_measurements_file_and_report_overlay():
    """data/measurements/auau200.csv (tools/fetch_measurements.py) feeds the report's data overlay."""
    import csv
    from pathlib import Path

    from hic import plot_flow_ensemble

    path = Path(__file__).resolve().parents[1] / "data" / "measurements" / "auau200.csv"
    rows = list(csv.DictReader(path.open()))
    observables = {r["observable"] for r in rows}
    assert {"dnch_deta", "dnch_deta_per_pair", "v2_2", "mean_pt_pion", "mean_pt_kaon", "mean_pt_proton"} <= observables
    central = [r for r in rows if r["observable"] == "dnch_deta" and r["centrality_low"] == "0"]
    assert float(central[0]["value"]) == pytest.approx(687.0)  # PHENIX 0-5%
    summary = {
        "centrality_low": 20.0, "centrality_high": 30.0, "n_part": 170.0, "dnch_deta": 300.0, "dnch_deta_error": 5.0,
        "eps2_2": 0.3, "eps3_2": 0.2, "v2_2": 0.07, "v2_2_error": 0.01, "v3_2": 0.04, "v3_2_error": 0.01,
        "v2_2_geometry_corrected": 0.075, "v2_2_geometry_corrected_error": 0.01,
        "v3_2_geometry_corrected": 0.041, "v3_2_geometry_corrected_error": 0.01,
        "mean_pt_charged_pion_gev": 0.5, "mean_pt_charged_pion_gev_error": 0.01,
        "mean_pt_charged_kaon_gev": 0.8, "mean_pt_charged_kaon_gev_error": 0.01,
        "mean_pt_proton_antiproton_gev": 1.1, "mean_pt_proton_antiproton_gev_error": 0.01,
        "pt_edges": [0.2, 1.0, 2.0], "v2_charged_pt": [0.05, 0.1], "v2_charged_pt_error": [0.01, 0.01],
        **{f"v2_{k}_pt": [0.05, 0.1] for k in ("pion", "kaon", "proton")},
        **{f"v2_{k}_pt_error": [0.01, 0.01] for k in ("pion", "kaon", "proton")},
    }
    panels = plot_flow_ensemble.build_panels({"classes": [{"summary": summary}]}, rows)
    names = [series["name"] for panel in panels for series in panel["series"]]
    assert any(name.startswith("STAR") for name in names)
    assert "PHENIX" in names


def test_geometry_correction_uses_the_run_nucleon_width():
    """The control-variate eccentricities must come from the same initial condition as the hydro events:
    wider nucleons smooth the source, so eps_3 of the class population must drop."""
    event_args = pipeline.parse_args(["--cpu", "--grid-size", "40", "--extent", "14"])
    scan = flow_ensemble.glauber_scan(event_args, 200, 20.0, seed=3)
    members = [r for r in scan if 20.0 <= r["centrality_percent"] < 40.0][:4]
    eps3 = {}
    for width in (0.3, 0.9):
        # Events whose v_n is exactly k_n eps_n: the corrected v_n{2} is k_n eps_n{2}(class) whatever the sample,
        # so only the population sampling error remains.
        eps = flow_ensemble.source_eccentricities(
            pipeline.parse_args(["--cpu", "--grid-size", "40", "--extent", "14", "--nucleon-width", str(width)]), members)
        k = {2: 0.2, 3: 0.1}
        flows = [{f"v{n}_ref_{part}": ((k[n] * row[i]) ** 2 * 1000.0 if part == "num" else 1000.0)
                  for i, n in enumerate((2, 3)) for part in ("num", "den")} for row in eps]
        raw = {n: k[n] * float(np.sqrt(np.mean(eps[:, i] ** 2))) for i, n in enumerate((2, 3))}
        result = {
            "settings": {"grid_size": 40, "extent": 14.0, "glauber_events": 200, "b_max": 20.0, "seed": 3,
                         "nucleon_width": width},
            "classes": [{"summary": {"centrality_low": 20.0, "centrality_high": 40.0, "v2_2": raw[2], "v2_2_error": 0.01,
                                     "v3_2": raw[3], "v3_2_error": 0.01},
                         "events": [{"seed": r["seed"], "passed": True, "flow": f} for r, f in zip(members, flows)]}],
        }
        summary = flow_ensemble.add_geometry_correction(result, 30)["classes"][0]["summary"]
        eps3[width] = summary["eps3_2_population_source"]
        population = flow_ensemble.source_eccentricities(
            pipeline.parse_args(["--cpu", "--grid-size", "40", "--extent", "14", "--nucleon-width", str(width)]),
            [r for r in scan if 20.0 <= r["centrality_percent"] < 40.0][:30])
        for i, n in enumerate((2, 3)):
            corrected = summary[f"v{n}_2_geometry_corrected"]
            assert corrected == pytest.approx(k[n] * summary[f"eps{n}_2_population_source"])
            squares = population[:, i] ** 2
            expected = 0.5 * squares.std(ddof=1) / squares.mean() / np.sqrt(30) * corrected
            assert summary[f"v{n}_2_geometry_corrected_error"] == pytest.approx(expected, rel=1e-6)
    assert eps3[0.9] < 0.9 * eps3[0.3]


def test_extended_runs_pool_into_the_first_events_of_each_class(tmp_path, monkeypatch):
    import json

    common = ["flow_ensemble", "--energy-scale", "80", "--classes", "20-40", "--glauber-events", "200",
              "--grid-size", "40", "--extent", "14", "--candidate-pool", "20000", "--population-events", "0", "--cpu"]
    for name, extra in (("a", ["--events-per-class", "1"]), ("b", ["--events-per-class", "2", "--first-event", "1"])):
        monkeypatch.setattr("sys.argv", common + extra + ["--output", str(tmp_path / f"{name}.json")])
        flow_ensemble.main()
    monkeypatch.setattr("sys.argv", ["flow_ensemble", "--from-json", str(tmp_path / "b.json"), str(tmp_path / "a.json"),
                                     "--population-events", "0", "--output", str(tmp_path / "merged.json")])
    flow_ensemble.main()
    parts = {name: json.loads((tmp_path / f"{name}.json").read_text()) for name in ("a", "b", "merged")}
    scan = flow_ensemble.glauber_scan(flow_ensemble.pipeline.parse_args(["--cpu", "--grid-size", "40", "--extent", "14"]),
                                      200, 20.0, 7)
    expected = [r["seed"] for r in scan if 20 <= r["centrality_percent"] < 40][:2]
    assert [e["seed"] for e in parts["a"]["classes"][0]["events"]] == expected[:1]
    assert [e["seed"] for e in parts["b"]["classes"][0]["events"]] == expected[1:]
    merged = parts["merged"]
    assert [e["seed"] for e in merged["classes"][0]["events"]] == expected
    assert merged["classes"][0]["summary"]["events"] == 2 and merged["settings"]["events_per_class"] == 2
    with pytest.raises(ValueError, match="twice"):
        flow_ensemble.merge_runs([parts["a"], parts["a"]])
    other = json.loads(json.dumps(parts["b"]))
    other["settings"]["eta_over_s"] = 0.2
    with pytest.raises(ValueError, match="eta_over_s"):
        flow_ensemble.merge_runs([parts["a"], other])
    hot = json.loads(json.dumps(parts["b"]))
    hot["settings"]["freezeout_temperature"] = 0.155
    with pytest.raises(ValueError, match="freezeout_temperature"):
        flow_ensemble.merge_runs([parts["a"], hot])
    legacy = json.loads(json.dumps(parts["b"]))
    del legacy["settings"]["freezeout_temperature"]  # runs that predate the option used 0.145 GeV
    assert flow_ensemble.merge_runs([parts["a"], legacy])["settings"]["freezeout_temperature"] == 0.145
    rescaled = json.loads(json.dumps(parts["b"]))
    rescaled["settings"]["bulk_delta_f"] = "rescaled"
    with pytest.raises(ValueError, match="bulk_delta_f"):
        flow_ensemble.merge_runs([parts["a"], rescaled])
    del legacy["settings"]["bulk_delta_f"]  # runs that predate the option used the linear Chapman-Enskog delta f
    assert flow_ensemble.merge_runs([parts["a"], legacy])["settings"]["bulk_delta_f"] == "ce"


def test_switching_temperature_reaches_the_events(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr("sys.argv", ["flow_ensemble", "--energy-scale", "80", "--classes", "20-40", "--glauber-events", "200",
                                     "--grid-size", "40", "--extent", "14", "--candidate-pool", "20000",
                                     "--population-events", "0", "--cpu", "--events-per-class", "1",
                                     "--freezeout-temperature", "0.16", "--output", str(tmp_path / "hot.json")])
    flow_ensemble.main()
    run = json.loads((tmp_path / "hot.json").read_text())
    event = run["classes"][0]["events"][0]
    assert run["settings"]["freezeout_temperature"] == 0.16
    # Hydro stops once the hottest cell has cooled below the switching temperature.
    assert 0.155 < event["final_max_temperature_gev"] < 0.16


def test_published_fit_options_reach_the_events_and_the_scan(tmp_path, monkeypatch):
    """Geometry, eta/s(T), zeta/s(T) and second-order options: same geometry in scan and event, kept in merge settings."""
    import json

    monkeypatch.setattr("sys.argv", [
        "flow_ensemble", "--energy-scale", "60", "--classes", "20-40", "--glauber-events", "100", "--grid-size", "40", "--extent", "14",
        "--candidate-pool", "20000", "--population-events", "10", "--cpu", "--events-per-class", "1", "--initial-shear", "free-streaming",
        "--nucleon-width", "1.19", "--nucleon-min-distance", "1.375", "--collision-profile", "gaussian", "--reduced-thickness-p", "0.063",
        "--nucleon-constituents", "4", "--constituent-width", "0.5", "--fluctuation-k", "1", "--tau-initial", "0.05", "--tau0", "1.0", "--eta-over-s", "0.042", "--eta-over-s-slope", "0.38",
        "--eta-over-s-low-slope", "-0.729", "--eta-kink-temperature", "0.268", "--shear-relaxation", "5.62", "--second-order", "dnmr",
        "--zeta-over-s-max", "0.127", "--zeta-peak-temperature", "0.12", "--zeta-width", "0.025", "--zeta-skewness", "0.095",
        "--output", str(tmp_path / "map.json")])
    flow_ensemble.main()
    run = json.loads((tmp_path / "map.json").read_text())
    event = run["classes"][0]["events"][0]
    assert event["seed"] and run["classes"][0]["summary"]["eps2_2_population_source"] > 0.0
    settings = run["settings"]
    options = flow_ensemble.initial_condition_options(settings) + flow_ensemble.pass_through(settings, flow_ensemble.HYDRO_OPTIONS)
    args = pipeline.parse_args(options)
    params = pipeline.viscous_parameters(args)
    assert (args.nucleon_min_distance, args.collision_profile, args.tau_initial) == (1.375, "gaussian", 0.05)
    assert (args.nucleon_constituents, args.constituent_width) == (4, 0.5)
    assert (params.eta_over_s_low_slope, params.eta_kink_temperature, params.shear_relaxation) == (-0.729, 0.268, 5.62)
    assert (params.second_order, params.zeta_skewness) == ("dnmr", 0.095)
    other = json.loads(json.dumps(run))
    other["settings"]["second_order"] = "basic"
    with pytest.raises(ValueError, match="second_order"):
        flow_ensemble.merge_runs([run, other])
