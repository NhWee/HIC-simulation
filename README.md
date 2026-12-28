# HIC-simulation

GPU-accelerated numerical and visual prototypes for relativistic heavy-ion
collisions, with a reproducible Blender pipeline for an Au+Au event.

The repository contains three levels of tooling:

- a physics-driven Blender pipeline built from a numerical event cache
- a native PySide field simulator for interactive exploration
- smaller Glauber, hydrodynamics, particlization, validation, and educational tools

The Blender result is generated from calculated fields and sampled particles;
the plasma expansion and particle trajectories are not hand animated.

## Representative result

![Landau-matched QGP hydrodynamization for the reference Au+Au event](docs/assets/qgp-hydrodynamization.webp)

The reference event is Au+Au at `sqrt(sNN)=200 GeV`, `b=5.7 fm`, seed 17.
The bright interior is the hydrodynamic temperature field, the highlighted
core is `T>=165 MeV`, and the outer contour marks `Tsw=145 MeV`.

| Collisionless pre-equilibrium | Sampled hadrons after particlization |
| --- | --- |
| ![Landau-frame effective-temperature field during pre-equilibrium](docs/assets/qgp-formation.webp) | ![Pion, kaon, and proton classes after Cooper-Frye sampling](docs/assets/sampled-hadrons.webp) |

Indicative values from the reference run (stored with tolerances in
`tests/reference/blender_event_audit.json` and checked by CI on CPU):

| Observable | Result |
| --- | ---: |
| Glauber geometry | `Npart=236`, `Ncoll=574` |
| Pre-equilibrium interval | `0.1 -> 0.6 fm/c` |
| Maximum Landau effective temperature | `401 -> 254 MeV` |
| Energy-weighted handoff pre-flow | `0.149 c` |
| QGP-core cells at hydrodynamization | `3594` |
| Sampled hadrons | `900` |
| Mean transverse momentum (charged, after decays) | `0.451 GeV` |
| Mean pT of pi / K / p (charged) | `0.41 / 0.55 / 0.77 GeV` |
| Reaction-plane `v2` (charged) | `0.018` (single-sample Monte Carlo spread about 0.004) |
| Entropy above `Tsw` at `tau0` / through freeze-out | `705 / 700` per unit rapidity |
| Charged `dN/deta` after resonance decays | `71` |
| Hadron-resonance-gas / lattice entropy density at `Tsw` | `0.884` |

These values are regression references rather than experimental predictions.
The reference keeps the uncalibrated `--initial-peak-energy 6`; calibrate it
with `hic/calibrate_normalization.py` against a measured `dNch/deta` (ROADMAP P0-2
and P2-2). The rendered images above predate the exact Milne
source terms (P0-3), the lattice-QCD equation of state (P0-1), the freeze-out
surface (P0-4, P1-3), resonance decays (P2-2) and the second-order solver (P1-1) described in [docs/ROADMAP.md](docs/ROADMAP.md);
re-render them with `.\run_reproduce_blender.ps1`.
The complete run writes a 13-second, 1280 x 720, 24 fps Blender animation and
a machine-readable physics audit.

## Physics scope

The reference Blender event uses:

1. Woods-Saxon Au nuclei and event-by-event Monte Carlo Glauber geometry
2. wounded-nucleon plus binary-collision energy deposition
3. transverse collisionless free streaming from `tau=0.1` to `0.6 fm/c`
4. transport of `T00`, `T0i`, and `Tij`, with timelike-eigenvector Landau matching
5. the HotQCD (2+1)-flavor lattice-QCD equation of state, tabulated
   thermodynamically consistently by `hic/lattice_eos.py`
6. boost-invariant 2+1D ideal relativistic hydrodynamics, second-order
   Kurganov-Tadmor transport with Strang-split Milne source terms (`--solver kt`)
7. a `Tsw=145 MeV` isothermal hypersurface built cube by cube in (tau, x, y)
   from the hot parts of each cube's faces, so its flux closes exactly
8. positive-contribution Cooper-Frye sampling of a hadron resonance gas (229
   charge states up to about 1.8 GeV, `hic/hadrons.py`); the mean multiplicity is
   the Cooper-Frye integral (`--particles 0` samples the hadron count from it,
   the default draws 900 hadrons at the surface for display)
9. strong and electromagnetic resonance decays (isospin-resolved two-body and
   phase-space three-body channels; weak decays are not performed)
10. ballistic free streaming of the final hadrons

The visualization marks a `T>=165 MeV` QGP core separately from the 145 MeV
particlization contour. The pre-equilibrium color field uses a Landau-frame
effective temperature as a diagnostic; it is not a claim of local thermal
equilibrium before hydrodynamization.

Second-order (MIS/14-moment) shear and bulk viscous hydrodynamics is available
as an opt-in (`--eta-over-s`, `--zeta-over-s-max`; default 0 = ideal fluid,
`hic/viscous_hydro.py`) with the Grad shear delta-f in Cooper-Frye. It is validated
against the Bjorken MIS ODE, exact linearized shear/sound waves and the
Israel-Stewart Gubser flow and the Song-Heinz Cu+Cu benchmark
(`tests/test_viscous.py`, `tools/song_heinz_cucu.py`). `--initial-shear free-streaming`
hands the full free-streaming T^munu to hydro as the initial shear and bulk stress.
In a multiplicity-matched Au+Au ensemble (eta/s = 0.16, free-streaming stress)
v2{2} drops by 15-28% and v3{2} by 27-43% relative to the ideal fluid on the same
events, which removes more than half of the ideal-fluid v2 excess over STAR; mean pT
rises by 4-6% (see `docs/ROADMAP.md` and
`docs/results/flow_ensemble_auau200_visc016_fs.csv`). Started from the free-streaming
bulk pressure, bulk viscosity is stable up to (zeta/s)_max = 0.2, and a Chapman-Enskog
bulk delta-f (Landau-matched over the resonance gas) carries Pi into Cooper-Frye.
With (zeta/s)_max = 0.1 the pion mean-pT excess over STAR falls from +42-55% to
+10-13%. An eta/s scan (0.08-0.36; `--eta-over-s-slope` adds a linear eta/s(T)
above 154 MeV; 24 events per class) shows that no single eta/s fits STAR v2{2} and
v3{2} together: v2 alone prefers 0.145 +- 0.012 and v3 alone 0.26 +- 0.02 (hydro only,
about 5 sigma apart; `docs/assets/eta-scan-vs-eta.png`, `docs/assets/eta-scan.png`);
eta/s(T) = 0.08 + 1.0/GeV (T - 154 MeV) gives the flow of a constant ~0.105-0.11.
`--afterburner` runs a simplified hadronic cascade (`hic/hadronic_cascade.py`:
stochastic test-particle collisions with additive-quark-model cross sections,
baryon-antibaryon annihilation, resonance decays in flight); in 20-50% centrality
it raises v2 by 9 +- 1% and v3 by 18 +- 4% (120 events), and the proton mean pT by ~6%.
Initial-condition tests (`--tau0`, `--nucleon-width`; 24 events per class,
`docs/assets/ic-tests.png`; extend a run with `--first-event` and pool parts with
`--from-json a.json b.json ...`): the baseline overshoots STAR v3/v2 by a factor
1.40 +- 0.06 and the v2 slope (40-50% over 0-20%, relative to STAR) by 1.17 +- 0.06
(model statistics only). A longer free-streaming time raises v2 and v3 together and
the pion mean pT (from +12% to +24% over STAR at tau0 = 1.5 fm/c), and leaves v3/v2
as bad or slightly worse (1.46-1.50). A 0.8 fm nucleon lowers v3/v2 and the slope to
1.26 +- 0.05 and 1.09 +- 0.05, but it also lowers v2 by 13%, and an estimate from the
eta/s scan suggests that lowering eta/s to restore v2 brings both back.
`--reduced-thickness-p` deposits the TRENTo generalized mean of the participant
thicknesses (p = 0: sqrt(T_A T_B)) and `--fluctuation-k` adds Gamma(k) weights per
nucleon; centrality then follows the integral of the fluctuating source.
`--nucleon-constituents n --constituent-width v` splits every participant into n Gaussians of
width v without changing the mean nucleon (`--nucleon-width`) or the collisions. At eta/s = 0.16,
p = 0 with k = 1 raises v2 by 17-27% and gives v3/v2 1.32 +- 0.05 and a slope of
1.11 +- 0.05. Combined with the eta/s scan (assuming the two factorise), v2 and v3 then
prefer the same eta/s, ~0.27 for hydro alone, where the baseline left them 5 sigma apart.
A direct run at eta/s = 0.28 confirms this: v2 is 0.95-1.04 and v3 0.91-1.14 of STAR
(chi2 9.8 for 8 points), with a slope of 1.08 +- 0.04 and v3/v2 1.06 +- 0.05, but the
pion mean pT rises to 16-19% above STAR. The hadronic afterburner raises v2 by
9.5 +- 1.1% and v3 by 18 +- 6% there, the same as for the baseline at eta/s = 0.16,
so with rescattering the joint fit moves to eta/s ~0.33.
Raising the bulk viscosity peak to (zeta/s)_max = 0.18 (`--freezeout-temperature` sets
the switching temperature, kept at 0.145 GeV) brings the identified mean pT to STAR
(pion 0.99-1.03 with the afterburner; chi2 94 -> 11 over pi, K, pbar in five classes,
`docs/assets/zeta-pt.png`). It lowers v2 and v3 by the same 8%, and with the afterburner
v2 and v3 are then fitted together at eta/s ~0.29 (chi2 9.1 for 8 points at 0.28).
A mass-ordering check (`docs/assets/mass-ordering.png`,
`docs/results/mass_ordering_check_eta028_trentop0_k1.csv`) withdraws that fit. At
(zeta/s)_max = 0.18 the bulk pressure on the switching surface is -50% to -78% of the
equilibrium pressure, far outside the linear Chapman-Enskog delta-f. That delta-f then
raises the pbar/pi- ratio by 60-80%, to pbar yields 1.7-2.3 times PHENIX.
`--bulk-delta-f rescaled` (in `hic.blender_event_pipeline` and `hic.flow_ensemble`) replaces
it with a positive, Landau-matched momentum rescaling, f = z f_eq(p/lambda) (Pratt-Torrieri
form), which leaves the species ratios unchanged. With it the mean pT inside PHENIX's
measured ranges wants (zeta/s)_max ~0.05-0.06. Refitted with 120-event ensembles at
(zeta/s)_max = 0.05 and eta/s = 0.40 and 0.56 (afterburner;
`docs/assets/rescaled-refit.png`, `docs/results/flow_ensemble_auau200_eta0{40,56}_zeta005_rescaled_trentop0_k1_afterburner_24ev.csv`),
the multiplicity (0.95-1.08 of data in every class) and the measured-range mean pT match,
but v2 and v3 then need eta/s = 0.58 +- 0.04 (v3 alone 0.51), far above usual values, and
the v2 centrality shape fails (30-50% stays 14-16% high; chi2 30 for 8 points). The
rescaled correction itself raises v2 by 11-17% and v3 by 37-62% at |Pi|/P ~0.2-0.3 (CE:
2-4% and 9-14%), so the bulk delta-f model, not eta/s, dominates the flow here.
Rechecking the initial state under the same bulk correction (24 variants;
`docs/results/initial_condition_scan_rescaled_forecast.csv`, `docs/assets/initial-state-recheck.png`),
the nucleon width matters most. Widening it from 0.45 to 1.0 fm lowers the fitted eta/s to
0.32 +- 0.04 (chi2 11 for 8 points, 240 events at eta/s 0.28 and 0.40), and the full-range mean pT
then also matches PHENIX (chi2 4-6 for 15 points). The v2 centrality shape is still off (0-20% low by
~7%, 40-50% high by ~9%), the 40-50% multiplicity is 14% high, and 1.0 fm exceeds the ~0.7 fm limit from the measured
Pb-Pb cross section (arXiv:2206.13522); at 0.7 fm the forecast is eta/s ~0.47. Swapping only the bulk
delta-f on the same hydro (w 1.0 fm; `docs/assets/bulk-delta-f-comparison.png`,
`docs/results/bulk_delta_f_comparison_width10_zeta005_fit.csv`) moves the fit from 0.34 +- 0.03 (rescaled, chi2 10.5)
to 0.21 +- 0.01 (linear CE, chi2 4.0, v2 centrality shape within ~4%). The data do not pick one: CE describes the flow
better, but its pbar/pi- ratio is ~30% (2 sigma) above PHENIX while the rescaled one agrees, and the mean pT inside the
measured ranges fits both. The 0.13 gap is therefore a model systematic on eta/s. Halving the bulk
viscosity to (zeta/s)_max = 0.025 (`docs/assets/bulk-delta-f-vs-zeta.png`, `docs/results/bulk_delta_f_vs_zeta_width10_fit.csv`)
shrinks it to 0.04 +- 0.01: eta/s = 0.25 +- 0.01 (CE, chi2 7.2) and 0.29 +- 0.02 (rescaled, chi2 11.7). The price is a harder
pion spectrum, 12% (CE) and 6% (rescaled) above PHENIX in the measured range, and 18% at zero bulk viscosity. At 0.7 fm,
about the largest width the Pb-Pb cross section allows, the same setup needs eta/s = 0.38 +- 0.02 (CE, chi2 7.6) or 0.45 +- 0.03
(rescaled, chi2 17.2), and the pion mean pT rises to 18% (CE, 2.4 sigma) and 10% (rescaled) above PHENIX
(`docs/assets/nucleon-width-zeta0025.png`, `docs/results/nucleon_width_zeta0025_fit.csv`). The nucleon width (0.13-0.17 for 0.7 -> 1.0 fm)
is therefore a larger systematic on eta/s than the bulk delta-f, and every fit lies at or above the top of the usual RHIC range (0.08-0.2).
To find out why, the most probable parameters of a published fit (JETSCAPE, arXiv:2011.01430) were run in this model
(`docs/assets/published-fit-test.png`, `docs/results/published_fit_{vn,swaps,eccentricities}.csv`). Its CE set, with eta/s ~0.1,
reproduces STAR v2 and v3 here without any refit (0.88-1.13 of data, chi2 10.4 for 8 points) and the mean pT, with 14-19% too few
hadrons. The large eta/s comes from the inputs: the published geometry (nucleon width 1.19 fm, a minimum nucleon distance, Gaussian
collision profile) has 18% smaller eps2 and lowers the needed eta/s by 0.19 (v2) or 0.11 (v3), and the second-order transport terms this
model lacks by default lower it by 0.03-0.05. A 1.19 fm nucleon is far above the ~0.7 fm cross-section limit, however. The PTB set
(width 0.81 fm) overshoots v2 by 9-48%, which is not understood yet. Refitting with those three ingredients switched on
(`--nucleon-min-distance 1.375 --collision-profile gaussian --second-order dnmr`; `docs/assets/second-order-geometry-refit.png`,
`docs/results/second_order_geometry_refit_{fit,vn,eta_response,eccentricities}.csv`) lowers eta/s by 35-42%: to 0.155 +- 0.009 (CE) and
0.181 +- 0.007 (rescaled) at a nucleon width of 1.0 fm, inside the usual RHIC range, and to 0.24 +- 0.01 and 0.26 +- 0.01 at 0.7 fm.
The nucleon-width systematic shrinks to 0.08-0.09 and the bulk delta-f one to 0.02-0.03. The fits do not get better, though:
with four times more Glauber events for the class eccentricities, chi2 is 12.5 / 21.0 at 1.0 fm and 18.3 / 38.4 at 0.7 fm (the earlier
setup, refitted the same way, gives 10.8 / 18.6 and 13.1 / 27.5 instead of the smaller values quoted above). The 0-20% v2 stays 7-13% low and
the pion mean pT 15-35% above STAR. Fitting eta/s and (zeta/s)_max together to the flow and to the mean pT inside PHENIX's measured
range, with a minimum nucleon distance of 0.9 fm (560 events; `docs/assets/flow-and-mean-pt-fit.png`,
`docs/results/flow_and_mean_pt_{fit,fit_points,eta_vs_zeta,responses}.csv`), matches both: the pi, K and pbar mean pT come out at
0.97-1.06 of PHENIX with eta/s = 0.158 +- 0.011 (CE, chi2 12.8 for 11 points) and 0.206 +- 0.009 (rescaled, chi2 16.0) at 1.0 fm, and
0.230 +- 0.013 (chi2 15.5) and 0.296 +- 0.012 (chi2 21.5) at 0.7 fm. (zeta/s)_max is only loosely fixed, 0.06-0.09 (CE) and 0.02-0.06
(rescaled). The systematics on eta/s are 0.07-0.09 from the nucleon width and 0.05-0.07 from the bulk delta-f. CE still gives a pbar/pi-
ratio ~2.3 sigma above PHENIX, and the 0-20% v2 stays 4-10% low. Those ensembles reuse many of the same events, so both nucleon widths
were rerun with new seeds (240 independent events, criteria fixed beforehand; `docs/assets/independent-events-check.png`,
`docs/results/independent_events_{test,vn,fit}.csv`). The 0-20% v2 relative to 20-30% is again low, but by 6% instead of 10% and only at
2.1 sigma, so the deficit is neither confirmed nor excluded; STAR's own errors, not the number of events, now limit this test. With
both samples (48 events per class) the fit gives eta/s = 0.154 +- 0.010 (CE, chi2 7.9 for 11 points) and 0.202 +- 0.010 (rescaled,
chi2 6.7) at 1.0 fm, and 0.226 +- 0.011 (chi2 15.2) and 0.286 +- 0.015 (chi2 29.8, p = 0.0005) at 0.7 fm: the wider nucleon describes the
data well, and the narrow one with the rescaled delta-f does not. A deformed gold nucleus (`--nucleus-beta2 --nucleus-gamma
--nucleus-beta4`; Glauber estimate only, `docs/assets/deformed-gold-eccentricity.png`, `docs/results/deformed_gold_*.csv`) raises
eps2 by 8-9% in 0-5% but the 0-20% to 20-30% ratio by only 1.3-1.8 +- 0.6%, which is 12-26% of the deficit, so deformation is not its
main cause. Fitting the nucleon width too (Glauber eccentricities at 0.5-1.2 fm, hydro response interpolated between 0.7 and 1.0 fm;
`docs/assets/nucleon-width-fit.png`, `docs/results/nucleon_width_fit_*.csv`) gives a lower limit of about 1 fm in this model (0.97 fm with
the Chapman-Enskog delta-f, 1.03 fm with the rescaled one, delta chi2 = 4). That contradicts the measured Pb-Pb cross section, which wants less than
0.7 fm, so the wide nucleon may stand in for something the model lacks. The v2^2-mean pT correlation rho2, which was not fitted, confirms this
(`docs/assets/v2-meanpt-correlation.png`, `docs/results/v2_meanpt_correlation_*.csv`): against STAR's 0.135 +- 0.008 in 10-50% the model gives
0.11 at a width of 0.5 fm, 0.06-0.09 at 0.7 fm and 0.05-0.07 at 1.0 fm, so widths of 1 fm and more are excluded by about 4 sigma and no single width
describes flow, mean pT and rho2 together. Constituents inside a 1.0 fm nucleon (initial-state estimate, `docs/assets/nucleon-constituents.png`,
`docs/results/nucleon_constituents_*.csv`) keep the flow fit and raise rho2 to 0.08-0.13, but the only configuration that passes both misses the
centrality dependence of the multiplicity by 19%; they also move the fitted eta/s to 0.19-0.31, so eta/s depends on the assumed nucleon structure. Raising the reduced-thickness parameter p to 0.3
(`docs/assets/reduced-thickness-p.png`, `docs/results/reduced_thickness_p_*.csv`) repairs the multiplicity but overshoots v3 by 13-50%; a window near p = 0.25,
found only afterwards, passes all three narrowly and disappears once multiplicity smearing or rescattering is included. Solving 216 events again in hydro
with constituents (`docs/assets/constituent-hydro-check.png`, `docs/results/constituent_hydro_check_*.csv`) supports the estimate for v2 (within 3%) and rho2
(within its 0.04 sensitivity), but v3 responds 6-12% more strongly and the mean pT rises only half as much as estimated. With these measured values the p = 0.25
window closes (chi2 17.6 against a limit of 16.9 with the Chapman-Enskog delta-f), because of v3 rather than rho2. Solving p = 0.20
directly with 240 new events and hadronic rescattering (`docs/assets/p020-hydro-check.png`, `docs/results/p020_*.csv`), under limits fixed beforehand, gives a multiplicity shape within 8%
and rho2 within 2 sigma of STAR even with multiplicity smearing and rescattering (0.09-0.10, still 25-37% low), but the flow and mean-pT fit misses its limit (chi2 21.7 / 17.8 against 16.9,
statistical error 6), mainly because v2 is 7% low in 0-20% and 5-7% high in 20-30%. Deciding collisions between
constituents instead of nucleons (initial-state estimate, `docs/assets/constituent-collisions.png`, `docs/results/constituent_collisions_*.csv`; the rule of arXiv:1808.02106, not yet an option
of `hic/`) brings the multiplicity shape within 9% already at p = 0 while the flow fit still passes, but rho2 stays 2.9 sigma low with the rescaled delta-f once multiplicity smearing and
rescattering are included. Letting only the constituents that were hit deposit matter makes the multiplicity worse. The mean-pT mass ordering itself
(0-5% K/pi 1.50, pbar/pi 2.33) lies between STAR (1.70, 2.61) and PHENIX (1.49, 2.11), within
1 sigma of both; the earlier "central kaons 12% low" comes from STAR's blast-wave
extrapolation. STAR's pion mean pT (measured to 0.78 GeV/c) is 7% below PHENIX's, so it is a
weak target for fits. The model antiproton mean pT now counts only antiprotons (it had
included the charged hyperons, +6-7%).

This is a physically constrained prototype, not a precision event generator.
It does not include a full 3+1D kinetic
pre-equilibrium solver, jet-medium interactions, a full hadronic transport
(SMASH/UrQMD; the built-in afterburner is a simplified cascade), resonance
spectral widths, or quantum statistics.

## Quick start

Requirements:

- Windows PowerShell
- Python 3.11 or newer
- Blender 5.1 or compatible for the Blender scene
- FFmpeg on `PATH` for MP4 encoding
- an NVIDIA GPU for the default CUDA 12.8 setup, or use CPU mode

Create the local environment:

```powershell
git clone https://github.com/NhWee/HIC-simulation.git
cd HIC-simulation
.\setup.ps1
```

For a machine without a compatible NVIDIA GPU:

```powershell
.\setup.ps1 -Cpu
```

To select a particular Python installation:

```powershell
.\setup.ps1 -PythonExe "C:\Path\To\python.exe"
```

## Reproduce the Blender result

Run validation, calculate the reference event, build the scene and previews,
and render the 13-second H.264 animation:

```powershell
.\run_reproduce_blender.ps1
```

CPU-only reproduction is supported but slower:

```powershell
.\run_reproduce_blender.ps1 -Cpu
```

Skip the full animation while checking the numerical cache, audit, scene, and
representative PNG previews:

```powershell
.\run_reproduce_blender.ps1 -SkipAnimation
```

The reference configuration is fixed by the reproduction script:

- Au+Au at `sqrt(sNN)=200 GeV`
- impact parameter `b=5.7 fm`
- random seed `17`
- `160 x 160` transverse grid
- 48 pre-equilibrium angular streams
- 900 sampled particles

Generated files are written to `outputs/` and intentionally ignored by Git.
See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for tested versions, expected
audit values, manual commands, and determinism notes.

## Blender controls

Calculate a new event and build the scene:

```powershell
.\run_blender_hic_scene.ps1
```

Change collision geometry or open the finished scene:

```powershell
.\run_blender_hic_scene.ps1 -ImpactParameter 9.0 -Seed 31 -Open
```

Reuse an existing event cache and render the animation:

```powershell
.\run_blender_hic_scene.ps1 -ReuseCache -RenderAnimation -NoPreviews
```

If Blender is not on `PATH`, pass its executable explicitly:

```powershell
.\run_blender_hic_scene.ps1 -BlenderPath "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"
```

## Validation

Run the hydrodynamic validation suite:

```powershell
.\run_hydro_validation.ps1 --output outputs\hydro_validation.csv
```

It checks uniform rest and boosted states, Gaussian-fireball conservation,
analytic Bjorken cooling, crossover-EoS substep convergence, and the analytic
Gubser flow (simultaneous transverse and boost-invariant longitudinal
expansion; the default Kurganov-Tadmor update reaches 1.2% L-infinity error in the
energy density on the default 160 x 160 grid and converges at second order, the
first-order Rusanov option 15%). Additional
benchmarks are available through:

```powershell
.\run_hydro_convergence.ps1 --grid-sizes 40,60,80 --cfl-values 0.15,0.25,0.35
.\run_hydro_shock_tube.ps1
```

The Blender event generator also writes
`outputs\blender_physics_event.audit.json` and exits unsuccessfully if its
causality, monotonicity, Landau-handoff, freeze-out, entropy-conservation, or
particle checks fail. The entropy check compares the entropy above `Tsw` at
`tau0` with the entropy flux through the freeze-out surface (within 5%).

### Automated tests

The `pytest` suite runs on CPU on Linux and Windows (GitHub Actions,
`.github/workflows/tests.yml`) and takes about half a minute:

```powershell
python -m pip install -r requirements-cpu.txt -r requirements-test.txt
python -m pytest
```

It covers the validation tools above, Glauber geometry sanity checks, and an
end-to-end run of the reference event compared against
`tests/reference/blender_event_audit.json` with per-observable tolerances.
After an intentional physics change, regenerate that file with
`python -m tests.reference_event` and commit it with the change.
`tests/test_known_issues.py` holds strict `xfail` checks for the defects listed
in [docs/ROADMAP.md](docs/ROADMAP.md); a fix turns them into XPASS failures, and
the marker is removed together with the fix.

## Other entry points

| Command | Purpose |
| --- | --- |
| `.\run_pyside_simulator_app.ps1` | Native interactive field and hadronization simulator |
| `.\run_glauber_ensemble.ps1 --events 200` | Monte Carlo Glauber event ensemble |
| `.\run_centrality_analysis.ps1` | Centrality-binned geometry analysis |
| `.\run_ideal_hydro_2d.ps1 --bjorken-expansion` | Standalone ideal-hydro prototype |
| `.\run_particlization.ps1` | Standalone freeze-out particle sampling |
| `.\run_event_pipeline.ps1 --events 3` | Small multi-event numerical pipeline |
| `.\run_visualize_results.ps1` | Plotly report from generated CSV files |
| `python -m hic.calibrate_normalization --parameter energy-scale --observable dnch_deta --target <dNch/deta>` | Tune the global `--energy-scale` (or `--initial-peak-energy`) to a multiplicity target |
| `python -m hic.flow_ensemble --energy-scale <K> --events-per-class 10` | Centrality-binned ensemble: dNch/deta, identified mean pT, v2{2}, v3{2}, v2{2}(pT), epsilon_n |
| `python -m hic.flow_ensemble --grid-size 180 --energy-scale 40.58 --eta-over-s 0.16 --zeta-over-s-max 0.1 --initial-shear free-streaming --afterburner` | Viscous ensemble with the hadronic afterburner (paired cascade on/off observables) |
| `python -m hic.flow_ensemble ... --zeta-over-s-max 0.05 --bulk-delta-f rescaled` | Positive, Landau-matched bulk correction at particlization (default `ce`: linear Chapman-Enskog; `none`) |
| `python -m hic.plot_flow_ensemble outputs/flow_ensemble.json [--data measured.csv]` | HTML report of an ensemble, optionally with measurements overlaid |
| `python tools/fetch_measurements.py` | Refresh `data/measurements/auau200.csv` (PHENIX dNch/deta, STAR v2 and identified mean pT) from HEPData |
| `python tools/make_pdg_reference.py` | Refresh the PDG reference used by the hadron tests (needs `pip install pdg`) |
| `.\run_visual_simulation.ps1` | Browser-playable qualitative simulation |
| `.\run_educational_visual.ps1` | Classroom-style educational board |
| `.\run_educational_simulator_app.ps1` | Lightweight native educational simulator |

## Repository layout

```text
data/                       compact crossover EoS table
docs/                       model notes
hic/                        numerical models and applications
tools/blender_hic_scene.py  cache-to-Blender scene builder
run_*.ps1                   reproducible Windows entry points
outputs/                    generated caches, reports, scenes, images, and video
```

## Model references

- [Free-streaming approximation and Landau matching](https://arxiv.org/abs/0812.3393)
- [Universal early transverse flow](https://arxiv.org/abs/0810.4325)
- [KoMPoST kinetic pre-equilibrium framework](https://arxiv.org/abs/1805.00961)
- [Cooper-Frye particlization](https://doi.org/10.1103/PhysRevD.10.186)
