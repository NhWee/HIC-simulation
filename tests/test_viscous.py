"""Second-order viscous hydrodynamics (ROADMAP P2-1) against independent solutions."""
import numpy as np
import pytest
import torch

import hic.viscous_hydro as vh
from hic.eos import EquationOfState

HBARC = 0.1973269804
CONFORMAL = EquationOfState(kind="conformal", speed_of_sound2=1 / 3, low_speed_of_sound2=1 / 3,
                            high_speed_of_sound2=1 / 3, transition_energy=1.0, transition_width=1.0)
A_SB = 10.0 / 0.4**4  # e = a T^4, so T(e = 10 GeV/fm^3) = 0.4 GeV


def temperature_of(energy):
    return (torch.clamp(energy, min=1.0e-12) / A_SB) ** 0.25


def bjorken_ode(e0, phi0, tau0, tau1, eta_over_s, steps=20000):
    """MIS Bjorken flow written independently in physical units (phi = -tau^2 pi^etaeta)."""
    h = (tau1 - tau0) / steps

    def rate(t, y):
        e, phi = y
        eta_over_w = eta_over_s * HBARC / (e / A_SB) ** 0.25  # eta / (e + p) in fm
        phi_ns = (4.0 / 3.0) * eta_over_w * (4.0 / 3.0) * e / t
        return np.array((-(4.0 / 3.0 * e - phi) / t, -(phi - phi_ns) / (5.0 * eta_over_w) - (4.0 / 3.0) * phi / t))

    y, t = np.array((e0, phi0)), tau0
    for _ in range(steps):
        k1 = rate(t, y)
        k2 = rate(t + h / 2, y + h / 2 * k1)
        k3 = rate(t + h / 2, y + h / 2 * k2)
        k4 = rate(t + h, y + h * k3)
        y, t = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), t + h
    return y


@pytest.mark.parametrize(("eta_over_s", "initial"), [(0.08, "ns"), (0.2, "ns"), (0.2, "zero")])
def test_viscous_bjorken_flow_matches_mis_ode(eta_over_s, initial):
    params = vh.ViscousParameters(eta_over_s=eta_over_s)
    energy = torch.full((4, 4), 10.0, dtype=torch.float64)
    zero = torch.zeros_like(energy)
    tau0, tau1, dt = 0.6, 3.0, 0.005
    state = vh.initial_state(energy, zero, zero, CONFORMAL, params, temperature_of, tau0, 0.2, initial_shear=initial)
    phi0 = float(state.shear[0, 0, 0] + state.shear[2, 0, 0])
    tau = tau0
    for _ in range(round((tau1 - tau0) / dt)):
        state = vh.viscous_step(state, tau, dt, 0.2, CONFORMAL, params, temperature_of)
        tau += dt
    prim = vh.recover_primitive(state, CONFORMAL, 1.0e-12)
    e_exact, phi_exact = bjorken_ode(10.0, phi0, tau0, tau1, eta_over_s)
    assert float(prim["e"][2, 2]) == pytest.approx(e_exact, rel=2.0e-3)  # first order in dt (operator splitting)
    assert float(state.shear[0, 2, 2] + state.shear[2, 2, 2]) == pytest.approx(phi_exact, rel=1.0e-2)
    # Viscous heating: noticeably hotter than ideal Bjorken cooling.
    assert float(prim["e"][2, 2]) > 1.1 * 10.0 * (tau0 / tau1) ** (4.0 / 3.0)


def bjorken_dnmr_ode(e0, phi0, bulk0, tau0, tau1, params, cs2, steps=20000):
    """Bjorken flow with the 14-moment second-order couplings, p = cs2 e, T = T(e) of CONFORMAL (phi = -tau^2 pi^etaeta)."""
    h = (tau1 - tau0) / steps
    slack = 1.0 / 3.0 - cs2

    def rate(t, y):
        e, phi, bulk = y
        w, temperature = (1.0 + cs2) * e, (e / A_SB) ** 0.25
        eta, zeta = params.eta_over_s * w / temperature * HBARC, params.zeta_over_s_max * w / temperature * HBARC
        tau_pi, tau_bulk = params.shear_relaxation * eta / w, zeta / (15.0 * slack**2 * w)
        dphi = (4.0 * eta / (3.0 * t) - phi + 9.0 / 70.0 / (cs2 * e) * phi**2 / 2.0) / tau_pi \
            - (4.0 / 3.0 + 10.0 / 21.0) * phi / t + 1.2 * 2.0 / 3.0 * bulk / t
        dbulk = (-zeta / t - bulk) / tau_bulk - 2.0 / 3.0 * bulk / t + 1.6 * slack * phi / t
        return np.array((-(w + bulk - phi) / t, dphi, dbulk))

    y, t = np.array((e0, phi0, bulk0)), tau0
    for _ in range(steps):
        k1 = rate(t, y)
        k2 = rate(t + h / 2, y + h / 2 * k1)
        k3 = rate(t + h / 2, y + h / 2 * k2)
        k4 = rate(t + h, y + h * k3)
        y, t = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), t + h
    return y


def test_second_order_couplings_match_the_bjorken_ode():
    cs2 = 0.2
    eos = EquationOfState(kind="conformal", speed_of_sound2=cs2, low_speed_of_sound2=cs2, high_speed_of_sound2=cs2,
                          transition_energy=1.0, transition_width=1.0)
    # A very wide bulk peak: zeta/s is constant.
    params = vh.ViscousParameters(eta_over_s=0.2, zeta_over_s_max=0.1, zeta_width=1.0e6, second_order="dnmr", shear_relaxation=4.0)
    energy = torch.full((4, 4), 10.0, dtype=torch.float64)
    assert float(eos.pressure(energy)[0, 0]) == pytest.approx(cs2 * 10.0)
    zero = torch.zeros_like(energy)
    tau0, tau1, dt = 0.6, 3.0, 0.0025
    state = vh.initial_state(energy, zero, zero, eos, params, temperature_of, tau0, 0.2, initial_shear="ns")
    phi0, bulk0 = float(state.shear[0, 0, 0] + state.shear[2, 0, 0]), float(state.bulk[0, 0])
    tau = tau0
    for _ in range(round((tau1 - tau0) / dt)):
        state = vh.viscous_step(state, tau, dt, 0.2, eos, params, temperature_of)
        tau += dt
    prim = vh.recover_primitive(state, eos, 1.0e-12)
    exact = bjorken_dnmr_ode(10.0, phi0, bulk0, tau0, tau1, params, cs2)
    got = float(prim["e"][2, 2]), float(state.shear[0, 2, 2] + state.shear[2, 2, 2]), float(state.bulk[2, 2])
    assert got[0] == pytest.approx(exact[0], rel=2.0e-3)
    assert got[1:] == pytest.approx(exact[1:], rel=1.0e-2)
    # The couplings matter here: without them the stresses differ by more than the tolerance.
    basic = vh.ViscousParameters(eta_over_s=0.2, zeta_over_s_max=0.1, zeta_width=1.0e6, shear_relaxation=4.0)
    other = vh.initial_state(energy, zero, zero, eos, basic, temperature_of, tau0, 0.2, initial_shear="ns")
    tau = tau0
    for _ in range(round((tau1 - tau0) / dt)):
        other = vh.viscous_step(other, tau, dt, 0.2, eos, basic, temperature_of)
        tau += dt
    assert abs(float(other.shear[0, 2, 2] + other.shear[2, 2, 2]) / got[1] - 1.0) > 0.03


def test_second_order_couplings_are_covariant():
    """The transverse components of pi_a^<mu sigma^nu>a agree with the 4x4 definition in a moving fluid."""
    rng = np.random.default_rng(4)
    v = np.array((0.5, -0.3))
    gamma = 1.0 / np.sqrt(1.0 - v @ v)
    u = gamma * np.array((1.0, *v, 0.0))
    metric = np.diag((1.0, -1.0, -1.0, -1.0))
    boost = np.eye(4)
    boost[0, 0], boost[0, 1:3], boost[1:3, 0] = gamma, gamma * v, gamma * v
    boost[1:3, 1:3] += (gamma - 1.0) * np.outer(v, v) / (v @ v)

    def tensor():
        a, b, c = rng.normal(size=3)
        rest = np.zeros((4, 4))
        rest[1:, 1:] = [[a, b, 0.0], [b, c, 0.0], [0.0, 0.0, -a - c]]
        return boost @ rest @ boost.T

    pi, sigma = tensor(), tensor()
    delta = metric - np.outer(u, u)
    product = pi.T @ metric @ sigma  # pi_alpha^mu sigma^{nu alpha}
    trace = np.einsum("ab,cd,ac,bd", pi, sigma, metric, metric)
    expected = 0.5 * (product + product.T) - delta * trace / 3.0
    as_field = lambda t: torch.tensor([t[1, 1], t[1, 2], t[2, 2]], dtype=torch.float64).view(3, 1, 1)
    one = torch.ones((1, 1), dtype=torch.float64)
    prim = {"vx": v[0] * one, "vy": v[1] * one, "ut": u[0] * one, "ux": u[1] * one, "uy": u[2] * one}
    _, pi_sigma, trace_pi_sigma = vh.second_order_couplings(as_field(pi), as_field(sigma), prim)
    assert torch.allclose(pi_sigma, as_field(expected), atol=1.0e-12)
    assert float(trace_pi_sigma) == pytest.approx(trace)
    assert expected @ metric @ u == pytest.approx(np.zeros(4), abs=1.0e-12)


def test_viscosity_shapes():
    """Piecewise-linear eta/s(T) and the skewed bulk peak at the CE best fit of arXiv:2011.01430 (Table of MAP values)."""
    params = vh.ViscousParameters(eta_over_s=0.042, eta_over_s_slope=0.38, eta_over_s_low_slope=-0.729, eta_kink_temperature=0.268,
                                  zeta_over_s_max=0.127, zeta_peak_temperature=0.12, zeta_width=0.025, zeta_skewness=0.095)
    t = torch.tensor([0.146, 0.268, 0.300, 0.110], dtype=torch.float64)
    assert vh.eta_over_s(params, t).tolist() == pytest.approx([0.042 + 0.729 * 0.122, 0.042, 0.042 + 0.38 * 0.032, 0.042 + 0.729 * 0.158])
    above, below = 0.025 * 1.095, 0.025 * 0.905
    expected = [0.127 / (1.0 + (d / width) ** 2) for d, width in ((0.026, above), (0.148, above), (0.180, above), (0.010, below))]
    assert vh.zeta_over_s(params, t).tolist() == pytest.approx(expected)
    falling = vh.ViscousParameters(eta_over_s=0.05, eta_over_s_slope=-1.0)
    assert float(vh.eta_over_s(falling, t)[2]) == 0.0  # never negative
    assert not vh.ViscousParameters().active and vh.ViscousParameters(eta_over_s_low_slope=-0.1).active


def linear_mis_solution(x, profile, t, eta_over_w, tau_pi, kind):
    """Exact linearized MIS evolution of a static conformal fluid, mode by mode in Fourier space."""
    k = 2.0 * np.pi * np.fft.fftfreq(x.size, d=x[1] - x[0])
    amplitudes = np.fft.fft(profile)
    out = np.zeros(k.size, dtype=complex)
    for i, kk in enumerate(k):
        if kind == "shear":
            # y = (u, pi^xy/(e+p)):  u' = -i k q,  tau_pi q' = -q - i k eta/(e+p) u   (pi_NS = -eta d_x u)
            matrix = np.array([[0.0, -1j * kk], [-1j * kk * eta_over_w / tau_pi, -1.0 / tau_pi]])
            y0 = np.array([1.0, -1j * kk * eta_over_w])
        else:
            # y = (de/(e+p), u, pi^xx/(e+p)):  de' = -i k u,  u' = -i k (cs2 de + q),
            # tau_pi q' = -q + 2 eta/(e+p) sigma^xx with sigma^xx = -(2/3) d_x u.
            cs2 = 1.0 / 3.0
            matrix = np.array([[0.0, -1j * kk, 0.0],
                               [-1j * kk * cs2, 0.0, -1j * kk],
                               [0.0, -(4.0 / 3.0) * 1j * kk * eta_over_w / tau_pi, -1.0 / tau_pi]])
            y0 = np.array([0.0, 1.0, -(4.0 / 3.0) * 1j * kk * eta_over_w])
        values, vectors = np.linalg.eig(matrix)
        coefficients = np.linalg.solve(vectors, y0)
        y_t = vectors @ (coefficients * np.exp(values * t))
        out[i] = amplitudes[i] * (y_t[0] if kind == "shear" else y_t[1])
    return np.fft.ifft(out).real


@pytest.mark.parametrize("kind", ["shear", "sound"])
def test_linear_waves_match_exact_mis_solution(kind):
    eta_over_s = 0.2
    nx, extent, dt, t_end, width, amplitude = 241, 12.0, 0.02, 3.0, 1.0, 0.01
    x = np.linspace(-extent, extent, nx)
    dx = x[1] - x[0]
    profile = amplitude * np.exp(-x**2 / (2 * width**2))
    energy = torch.full((5, nx), 10.0, dtype=torch.float64)
    u = torch.as_tensor(np.tile(profile, (5, 1)))
    vx, vy = (u, torch.zeros_like(u)) if kind == "sound" else (torch.zeros_like(u), u)
    params = vh.ViscousParameters(eta_over_s=eta_over_s, bjorken=False)
    state = vh.initial_state(energy, vx, vy, CONFORMAL, params, temperature_of, 1.0, dx, initial_shear="ns")
    t = 0.0
    for _ in range(round(t_end / dt)):
        state = vh.viscous_step(state, 1.0 + t, dt, dx, CONFORMAL, params, temperature_of)
        t += dt
    prim = vh.recover_primitive(state, CONFORMAL, 1.0e-12)
    numeric = (prim["vx"] if kind == "sound" else prim["vy"])[2].numpy()
    eta_over_w = eta_over_s * HBARC / 0.4
    exact = linear_mis_solution(x, profile, t_end, eta_over_w, 5.0 * eta_over_w, kind)
    ideal = linear_mis_solution(x, profile, t_end, 1.0e-9, 5.0e-9, kind)
    error = np.max(np.abs(numeric - exact)) / amplitude
    viscous_effect = np.max(np.abs(exact - ideal)) / amplitude
    assert viscous_effect > 0.04  # the test is sensitive to viscosity
    assert error < 0.1 * viscous_effect, (error, viscous_effect)


def gubser_is_ode(eta_over_s, rho0=-6.0, rho1=3.0, steps=36000, t_hat0=0.035):
    """Conformal Israel-Stewart Gubser flow (Marrochio et al., PRC 91, 014903 (2015)) in de Sitter time rho:
    dT/drho = T tanh(rho) (pibar/3 - 2/3),  tau_pi [dpibar/drho + (4/3) pibar^2 tanh rho] + pibar = (4/3)(eta/s)/T tanh rho,
    with tau_pi = 5 (eta/s)/T and pibar = -pi^varsigma_varsigma/(e+p). Any solution is an exact solution."""
    rho = np.linspace(rho0, rho1, steps + 1)
    h = rho[1] - rho[0]

    def rate(r, y):
        t_hat, pibar = y
        th = np.tanh(r)
        return np.array((t_hat * th * (pibar / 3.0 - 2.0 / 3.0),
                         ((4.0 / 3.0) * eta_over_s / t_hat * th - pibar) / (5.0 * eta_over_s / t_hat) - (4.0 / 3.0) * pibar**2 * th))

    y = np.array((t_hat0, (4.0 / 3.0) * eta_over_s / t_hat0 * np.tanh(rho0)))
    out = [y]
    for r in rho[:-1]:
        k1 = rate(r, y)
        k2 = rate(r + h / 2, y + h / 2 * k1)
        k3 = rate(r + h / 2, y + h / 2 * k2)
        k4 = rate(r + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(y)
    return rho, np.array(out)


def gubser_is_fields(tau, xx, yy, rho, solution, q=1.0):
    """e, v and pi^{xx, xy, yy} of the Gubser IS solution in Milne coordinates.

    In the local rest frame the shear tensor is diag(-pibar w/2, -pibar w/2, pibar w) along (radial, azimuthal,
    eta), with tau^2 pi^etaeta = pibar w; boosting the radial leg gives pi^ij = -(pibar w/2)(cosh^2 kappa r^i r^j + phi^i phi^j).
    """
    r2 = xx**2 + yy**2
    r = np.sqrt(r2)
    rho_here = np.arcsinh(-(1.0 - q * q * tau * tau + q * q * r2) / (2.0 * q * tau))
    t_hat = np.interp(rho_here, rho, solution[:, 0])
    pibar = np.interp(rho_here, rho, solution[:, 1])
    energy = A_SB * (t_hat / tau * HBARC) ** 4
    vr = 2.0 * q * q * tau * r / (1.0 + q * q * tau * tau + q * q * r2)
    cosh2 = 1.0 / (1.0 - vr**2)
    safe = np.where(r > 0, r, 1.0)
    cx, cy = np.where(r > 0, xx / safe, 1.0), np.where(r > 0, yy / safe, 0.0)
    lam = -pibar * (4.0 / 3.0) * energy / 2.0
    shear = np.stack((lam * (cosh2 * cx * cx + cy * cy), lam * (cosh2 - 1.0) * cx * cy, lam * (cosh2 * cy * cy + cx * cx)))
    return energy, vr * cx, vr * cy, shear


def gubser_viscous_errors(n, eta_over_s=0.2, tau0=1.0, tau1=2.0, extent=5.0, radius=2.0):
    rho, solution = gubser_is_ode(eta_over_s)
    x = np.linspace(-extent, extent, n)
    dx = x[1] - x[0]
    xx, yy = np.meshgrid(x, x)
    params = vh.ViscousParameters(eta_over_s=eta_over_s, regulator=10.0)
    energy, vx, vy, shear = (torch.as_tensor(a) for a in gubser_is_fields(tau0, xx, yy, rho, solution))
    state = vh.initial_state(energy, vx, vy, CONFORMAL, params, temperature_of, tau0, dx, initial_shear="zero")
    state.shear = shear.clone()
    gamma = 1.0 / torch.sqrt(1.0 - vx**2 - vy**2)
    state.conserved = vh.total_tensor(energy, gamma * vx, gamma * vy, state.shear, state.bulk, CONFORMAL)[0]
    back = 1.0e-3  # the exact flow just before tau0, for d_tau u in sigma^{mu nu}
    _, vx_b, vy_b, _ = (torch.as_tensor(a) for a in gubser_is_fields(tau0 - back, xx, yy, rho, solution))
    gamma_b = 1.0 / torch.sqrt(1.0 - vx_b**2 - vy_b**2)
    state.previous_u, state.previous_tau = torch.stack((gamma_b, gamma_b * vx_b, gamma_b * vy_b)), tau0 - back
    tau, dt = tau0, 0.25 * dx
    while tau < tau1 - 1.0e-9:
        h = min(dt, tau1 - tau)
        state = vh.viscous_step(state, tau, h, dx, CONFORMAL, params, temperature_of)
        tau += h
    prim = vh.recover_primitive(state, CONFORMAL, 1.0e-12)
    energy1, vx1, vy1, shear1 = gubser_is_fields(tau1, xx, yy, rho, solution)
    inside = xx**2 + yy**2 <= radius**2
    enthalpy = (4.0 / 3.0) * np.max(energy1[inside])
    return (np.max(np.abs(prim["e"].numpy() - energy1)[inside]) / np.max(energy1[inside]),
            np.max(np.hypot(prim["vx"].numpy() - vx1, prim["vy"].numpy() - vy1)[inside]),
            np.max(np.abs(state.shear.numpy() - shear1)[:, inside]) / enthalpy,
            np.max(np.abs(shear1)[:, inside]) / enthalpy)


def test_viscous_gubser_flow_converges_to_israel_stewart_solution():
    """Radial + longitudinal expansion with large flow: tests the projector (u pi a) terms, sigma with
    acceleration and the primitive inversion. Without the projector terms the shear error is ~7x larger."""
    coarse = gubser_viscous_errors(81)
    fine = gubser_viscous_errors(121)
    assert fine[3] > 0.05  # the shear stress is a sizeable fraction of e + p
    assert fine[0] < 0.015 and fine[1] < 0.002, fine
    assert fine[2] < 0.15 * fine[3], fine
    assert fine[0] < 0.7 * coarse[0] and fine[2] < 0.8 * coarse[2], (coarse, fine)


def test_shear_delta_f_is_traceless_and_orthogonal_in_moving_fluid():
    """Averaged over local-rest-frame directions at fixed energy, p^mu p^nu pi_mu_nu vanishes for a
    traceless pi orthogonal to u; this checks pi^{tau mu} and tau^2 pi^etaeta built from (pi^xx, pi^xy, pi^yy),
    the boost to the cell's eta_s and the momentum layout (z, x, y) used by the sampler."""
    from types import SimpleNamespace

    import hic.blender_event_pipeline as bep

    rng = np.random.default_rng(3)
    count = 400000
    vx, vy, eta = 0.55, -0.3, 0.7
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    rest_energy = np.full(count, 0.8)  # massless, LRF energy 0.8 GeV
    rest_momentum = rest_energy[:, None] * direction
    cosh = np.cosh(eta)
    beta = np.tile((np.tanh(eta), vx / cosh, vy / cosh), (count, 1))
    lab_energy, lab_momentum = bep.lorentz_boost(rest_energy, rest_momentum, beta)
    one = np.ones(1)
    surface = SimpleNamespace(velocity_x=vx * one, velocity_y=vy * one,
                              shear_xx=0.006 * one, shear_xy=-0.004 * one, shear_yy=0.01 * one)
    args = SimpleNamespace(freezeout_temperature=0.156)
    factor = bep.shear_delta_f_factor(args, surface, np.zeros(count, dtype=int), np.full(count, eta),
                                      lab_energy, lab_momentum)
    delta = factor - 1.0
    assert np.all(factor > 0.0)  # small stresses: no clipping, so the linear identity applies exactly
    assert np.std(delta) > 0.05  # the correction is not trivially zero
    assert abs(np.mean(delta)) < 5.0 * np.std(delta) / np.sqrt(count)


def test_viscous_event_produces_entropy_and_passes_audit():
    import hic.blender_event_pipeline as bep

    common = ["--cpu", "--grid-size", "64", "--extent", "12", "--particles", "1", "--candidate-pool", "20000",
              "--impact-parameter", "6.0", "--seed", "11"]
    ideal = bep.simulate(bep.parse_args(common), verbose=False).audit
    viscous = bep.simulate(bep.parse_args(common + ["--eta-over-s", "0.12"]), verbose=False).audit
    assert ideal["passed"] and viscous["passed"]
    assert abs(ideal["entropy_flux_ratio"] - 1.0) < 0.05
    assert 1.03 < viscous["entropy_flux_ratio"] < 1.5  # shear viscosity produces entropy
    assert viscous["dnch_deta"] > ideal["dnch_deta"]
    assert viscous["eta_over_s"] == 0.12


def test_reproduces_song_heinz_cucu_viscous_suppression():
    """Song & Heinz, PRC 77, 064901 (2008), Cu+Cu b = 7 fm, EOS I, eta/s = 0.08, tau_pi = 3 eta/sT, their Eq. (5):
    the flow anisotropy <|v_x| - |v_y|> ends 20-25% and the total momentum anisotropy eps'_p 40-50% below ideal."""
    from tools import song_heinz_cucu as sh

    axis = np.linspace(-10.0, 10.0, 81)
    dx = float(axis[1] - axis[0])
    xg, yg = np.meshgrid(axis, axis)
    scale = 30.0 / float(sh.wounded_nucleons(np.zeros(1), np.zeros(1), 0.0)[0])
    energy = torch.as_tensor(scale * sh.wounded_nucleons(xg, yg, 7.0) + 1.0e-12)
    xx, yy = torch.as_tensor(xg), torch.as_tensor(yg)
    results = {}
    for case in ("ideal", "song-heinz"):
        eta_over_s, c_pi, theta_coefficient, initial = sh.CASES[case]
        params = vh.ViscousParameters(eta_over_s=eta_over_s, shear_relaxation=c_pi, shear_theta_coefficient=theta_coefficient)
        rows = sh.run(case, params, energy, xx, yy, dx, 0.6, 3.6, 0.25, 0.130, 3.0, initial)
        results[case] = rows[-1]
        assert rows[-1]["tau_minus_tau0"] == pytest.approx(3.0)
    flow = results["song-heinz"]["flow_anisotropy"] / results["ideal"]["flow_anisotropy"] - 1.0
    total = results["song-heinz"]["eps_p_total"] / results["ideal"]["eps_p_total"] - 1.0
    assert -0.27 < flow < -0.17, flow
    assert -0.55 < total < -0.38, total


def test_free_streaming_stress_handoff_is_exact():
    """Keeping the free-streaming T^{mu nu} at tau0: T^{tau mu} is reproduced, the Landau-frame shear is
    traceless and orthogonal with p_L = 0 (tau^2 pi^etaeta = -e/3), and the bulk part is e/3 - P(e)."""
    import hic.blender_event_pipeline as bep

    args = bep.parse_args(["--cpu", "--grid-size", "64", "--extent", "12", "--impact-parameter", "6.0", "--seed", "11",
                           "--eta-over-s", "0.1", "--initial-shear", "free-streaming"])
    torch.set_grad_enabled(False)
    xx, yy, dx = bep.make_grid(args.grid_size, args.extent, torch.device("cpu"))
    eos = bep.build_table_eos(args.eos_table)
    geometry = bep.build_event_geometry(args, xx, yy, np.random.default_rng(args.seed))
    pre = bep.evolve_pre_equilibrium(args, geometry.source, eos)
    energy = torch.clamp(pre.final_energy_density, min=args.energy_floor)
    params = bep.viscous_parameters(args)
    state = vh.initial_state(energy, pre.final_velocity_x, pre.final_velocity_y, eos, params,
                             lambda e: bep.physical_temperature(eos, e), args.tau0, dx,
                             initial_shear="free-streaming", stress_tensor=pre.final_tensor)
    hot = energy > 0.05 * energy.max()
    scale = pre.final_tensor[0][hot].max()
    for k in range(3):
        assert float((state.conserved[k] - pre.final_tensor[k]).abs()[hot].max() / scale) < 1.0e-5
    _, _, _, pi_etaeta = vh.shear_time_components(state.shear, pre.final_velocity_x, pre.final_velocity_y)
    assert torch.allclose(pi_etaeta[hot], -energy[hot] / 3.0, rtol=1.0e-4)
    assert torch.allclose(state.bulk[hot], energy[hot] / 3.0 - eos.pressure(energy[hot]), rtol=1.0e-4, atol=1.0e-6)


def test_bulk_delta_f_keeps_landau_matching_and_carries_the_bulk_pressure():
    """Monte Carlo over the Boltzmann hadron gas at T_sw: sum_i int E delta f = 0 and
    sum_i int |p|^2/(3E) delta f = Pi, and the sampler applies it (Pi < 0 lowers <pT> and the energy per particle)."""
    from types import SimpleNamespace

    import hic.blender_event_pipeline as bep
    from hic.hadrons import hadron_table, number_densities

    temperature, bulk = 0.145, -0.004  # GeV, GeV/fm^3 (|Pi| / P ~ 0.13: no clipping)
    states, _ = hadron_table()
    species = np.asarray([i for i, h in enumerate(states) if h.name != "gamma"])
    density = number_densities(temperature)[species]
    rng = np.random.default_rng(5)
    count = 2_000_000
    chosen = species[rng.choice(species.size, size=count, p=density / density.sum())]
    mass = np.asarray([h.mass for h in states])[chosen]
    momentum = bep.sample_thermal_magnitudes(mass, temperature, rng)
    energy = np.sqrt(momentum**2 + mass**2)
    delta = bep.bulk_delta_f(temperature, np.full(count, bulk), energy, mass)
    assert np.mean(delta < -1.0) < 1.0e-3  # clipping in the sampler affects only the far tail
    n_total = density.sum()
    d_energy = n_total * np.mean(delta * energy)
    d_pressure = n_total * np.mean(delta * momentum**2 / (3.0 * energy))
    e_error = n_total * np.std(delta * energy) / np.sqrt(count)
    p_error = n_total * np.std(delta * momentum**2 / (3.0 * energy)) / np.sqrt(count)
    assert abs(d_energy) < 4.0 * e_error
    assert abs(d_pressure - bulk) < 4.0 * p_error + 0.01 * abs(bulk)

    one = np.ones(1)
    surface = bep.SurfaceResult(tau=one, x=0 * one, y=0 * one, velocity_x=0 * one, velocity_y=0 * one,
                                d_sigma_tau=one, d_sigma_x=0 * one, d_sigma_y=0 * one, heating=np.zeros(1, bool))
    args = SimpleNamespace(freezeout_temperature=temperature, candidate_pool=300000, particles=1, eta_window=0.5,
                           no_decays=True)
    ideal = bep.sample_cooper_frye_particles(args, surface, np.random.default_rng(1))
    surface.bulk = np.full(1, bulk)
    viscous = bep.sample_cooper_frye_particles(args, surface, np.random.default_rng(1))
    assert viscous.mean_pt_identified[0] < ideal.mean_pt_identified[0] - 0.005
    assert viscous.mean_pt < ideal.mean_pt


def test_rescaled_bulk_correction_is_positive_keeps_landau_matching_and_hadron_ratios():
    """f = z f_eq(p / lambda): the weight z lambda^3 is common to all species, the energy density is unchanged and the
    pressure shifts by Pi, also for |Pi| / P = 0.6 where the linear delta f is negative over most of momentum space."""
    from types import SimpleNamespace

    import hic.blender_event_pipeline as bep
    from hic.hadrons import hadron_table, hrg_thermodynamics, number_densities

    temperature = 0.145
    thermo = hrg_thermodynamics(temperature)
    states, names = hadron_table()
    species = np.asarray([i for i, h in enumerate(states) if h.name != "gamma"])
    density = number_densities(temperature)[species]
    rng = np.random.default_rng(3)
    count = 1_000_000
    chosen = species[rng.choice(species.size, size=count, p=density / density.sum())]
    mass = np.asarray([h.mass for h in states])[chosen]
    q = bep.sample_thermal_magnitudes(mass, temperature, rng)
    for bulk in (-0.6 * thermo["p"], -0.1 * thermo["p"], 0.2 * thermo["p"]):
        scale, weight = bep.bulk_rescaling(temperature, np.full(1, bulk))
        assert weight[0] > 0.0 and (scale[0] < 1.0) == (bulk < 0.0)
        p = scale[0] * q
        energy = np.sqrt(p * p + mass * mass)
        n_total = density.sum()
        e_mc = weight[0] * n_total * np.mean(energy)
        p_mc = weight[0] * n_total * np.mean(p * p / (3.0 * energy))
        assert abs(e_mc / thermo["e"] - 1.0) < 0.005
        assert abs(p_mc - (thermo["p"] + bulk)) < 0.005 * thermo["p"]

    one = np.ones(1)
    surface = bep.SurfaceResult(tau=one, x=0 * one, y=0 * one, velocity_x=0 * one, velocity_y=0 * one,
                                d_sigma_tau=one, d_sigma_x=0 * one, d_sigma_y=0 * one, heating=np.zeros(1, bool))
    args = SimpleNamespace(freezeout_temperature=temperature, candidate_pool=300000, particles=1, eta_window=0.5,
                           no_decays=True, bulk_delta_f="rescaled")
    ideal = bep.sample_cooper_frye_particles(args, surface, np.random.default_rng(1))
    surface.bulk = np.full(1, -0.3 * thermo["p"])
    rescaled = bep.sample_cooper_frye_particles(args, surface, np.random.default_rng(1))
    scale, weight = bep.bulk_rescaling(temperature, surface.bulk)
    # Same candidates with momenta scaled by lambda: <pT> scales by lambda, yields by z lambda^3, ratios unchanged.
    assert np.allclose(rescaled.mean_pt_identified, scale[0] * ideal.mean_pt_identified, rtol=1.0e-6)
    assert np.allclose(rescaled.dn_dy, weight[0] * ideal.dn_dy, rtol=1.0e-6)
    args.bulk_delta_f = "none"
    assert np.allclose(bep.sample_cooper_frye_particles(args, surface, np.random.default_rng(1)).mean_pt_identified,
                       ideal.mean_pt_identified)


def test_identified_protons_exclude_hyperons():
    import hic.blender_event_pipeline as bep
    from hic.hadrons import hadron_table

    _, names = hadron_table()
    picked = bep.identified_species([names[n] for n in ("pi+", "pi0", "K-", "K0", "p", "anti-p", "n", "Sigma+", "anti-Xi-", "Lambda")])
    assert picked.tolist() == [0, -1, 1, -1, 2, 2, -1, -1, -1, -1]
