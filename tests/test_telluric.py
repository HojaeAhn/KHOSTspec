"""Portable unit and physics tests for the HITRAN2020 LUT telluric module."""

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import warnings

from astropy.io import fits
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import telluric  # noqa: E402


@dataclass
class _DummySpectrum:
    """Minimal ArraySpectrum-compatible stand-in for isolated unit tests."""

    wave: np.ndarray
    flux: np.ndarray
    variance: np.ndarray
    valid: np.ndarray
    header: fits.Header = field(default_factory=fits.Header)
    metadata: dict = field(default_factory=dict)


@pytest.fixture(scope="module")
def sample_lut(tmp_path_factory):
    """Build a continuous full-range site LUT once for the telluric test module."""
    cache_dir = tmp_path_factory.mktemp("telluric_cache")
    cfg = {
        "elevation": 119.0,
        "Telluric": {
            "lut_cache_dir": str(cache_dir),
            "temperature_c": 0.0,
            "fwhm_grid": [3.0, 5.0, 7.5, 10.0, 12.0],
        },
    }
    lut_path = telluric.ensure_telluric_lut(cfg)
    return telluric.load_telluric_lut(lut_path)


def test_load_hitran_lines_reads_bundled_archive():
    """Verify the bundled HITRAN2020 archive contains expected O2 and H2O tables."""
    o2_lines, h2o_lines = telluric.load_hitran_lines()
    assert o2_lines.shape == (272, 8)
    assert h2o_lines.shape == (2021, 8)
    assert np.all(o2_lines[:, 0] == 7)
    assert np.all(h2o_lines[:, 0] == 1)


def test_ensure_telluric_lut_caches_by_site(tmp_path):
    """Build a continuous site LUT once and reuse the cached file on repeated calls."""
    cfg = {
        "elevation": 1378.0,
        "Telluric": {
            "lut_cache_dir": str(tmp_path),
            "temperature_c": 2.0,
            "fwhm_grid": [3.0, 5.0],
        },
    }
    first_path = telluric.ensure_telluric_lut(cfg)
    assert first_path.is_file()
    assert "v2_z1378m_T0C_fw3-5_n2_pwv95" in first_path.name
    mtime_first = first_path.stat().st_mtime_ns

    second_path = telluric.ensure_telluric_lut(cfg)
    assert second_path == first_path
    assert second_path.stat().st_mtime_ns == mtime_first

    lut = telluric.load_telluric_lut(first_path)
    assert lut.elevation_m == pytest.approx(1378.0)
    assert lut.pressure_hpa < 900.0
    assert lut.h2o_pwv_grid[-1] == pytest.approx(95.0)
    assert lut.w_h2o[0] <= 5860.0 and lut.w_h2o[-1] >= 7440.0
    assert lut.w_o2[0] <= 6250.0 and lut.w_o2[-1] >= 7035.0


def test_full_range_transmission_has_no_boundary_steps(sample_lut):
    """Verify continuous transmission has no steps at old window edges and covers out-of-band H2O."""
    wave = np.arange(5840.0, 7460.0, 0.5, dtype=np.float64)
    trans = telluric._evaluate_transmission(
        wave, airmass=1.3, pwv_eff=26.0, fw_o2=5.0, dl_o2=0.2, fw_h2=6.0, dl_h2=0.4, lut=sample_lut
    )
    # Check continuity across former window boundaries (6465, 6532, 6948, 7115, 7345 A).
    for edge in (6465.0, 6532.0, 6948.0, 7115.0, 7345.0):
        idx = int(np.searchsorted(wave, edge))
        assert abs(trans[idx] - trans[idx - 1]) < 0.015

    # Verify previously unmodeled H2O regions (Na D, H-alpha wing, 6948-7060, 7345-7432) are active.
    assert float(trans[(wave >= 5880.0) & (wave <= 5990.0)].min()) < 0.96
    assert float(trans[(wave >= 6532.0) & (wave <= 6600.0)].min()) < 0.985
    assert float(trans[(wave >= 6948.0) & (wave <= 7060.0)].min()) < 0.94
    assert float(trans[(wave >= 7345.0) & (wave <= 7432.0)].min()) < 0.96


def test_o2_atmosphere_model_matches_40layer_exact_voigt():
    """Verify 5-layer midpoint O2 pressures and 25 cm^-1 exact Voigt match a 40-layer reference."""
    p_hpa, n_o2, o2_layers, _ = telluric._build_atmosphere_layers(119.0, None, 0.0)
    p0_atm = p_hpa / 1013.25
    # Exact hydrostatic column-weighted mean pressure is 0.500 * p0.
    mean_p_frac = sum(wf * (p / p0_atm) for wf, p, _ in o2_layers)
    assert mean_p_frac == pytest.approx(0.500, abs=1e-4)

    # Compare O2-B equivalent width against an independent 40-layer exact Voigt reference.
    o2_lines, _ = telluric.load_hitran_lines()
    w5, tau5 = telluric._compute_optical_depth(
        o2_lines, o2_layers, n_o2, 14330.0, 14620.0, 0.01, mass_amu=31.99, q_exp=1.0
    )
    t0_k = 273.15
    edges = np.linspace(1.0, 0.0, 41)
    ref_layers = [
        (float(edges[i] - edges[i + 1]), p0_atm * float(0.5 * (edges[i] + edges[i + 1])),
         max(217.0, t0_k - 6.5 * (-8.435 * math.log(float(0.5 * (edges[i] + edges[i + 1]))))))
        for i in range(40)
    ]
    w40, tau40 = telluric._compute_optical_depth(
        o2_lines, ref_layers, n_o2, 14330.0, 14620.0, 0.01, mass_amu=31.99, q_exp=1.0
    )
    sel = (w5 >= 6862.0) & (w5 <= 6950.0)
    for airmass in (1.0, 2.0, 2.8):
        ew5 = float(np.trapezoid(1.0 - np.exp(-airmass * tau5[sel]), w5[sel]))
        ew40 = float(np.trapezoid(1.0 - np.exp(-airmass * tau40[sel]), w40[sel]))
        assert abs(ew5 / ew40 - 1.0) < 0.004


@pytest.mark.parametrize("pwv_eff_true", [3.0, 15.0, 26.0, 45.0])
def test_standard_joint_fit_recovers_offknot_fwhm_and_pwv(sample_lut, pwv_eff_true):
    """Joint standard fit eliminates fixed-PWV bias when O2-B and H2O FWHMs differ off-knot."""
    wave = np.arange(5900.0, 7420.0, 1.33, dtype=np.float64)
    valid = np.ones(len(wave), dtype=bool)
    airmass = 1.3
    fw_o2_true = 4.5
    fw_h2_true = 6.0
    dl_true = 0.30

    true_trans = telluric._evaluate_transmission(
        wave, airmass, pwv_eff_true, fw_o2_true, dl_true, fw_h2_true, dl_true, sample_lut
    )
    cont = 100.0 * (1.0 - 0.10 * (wave - 6800.0) / 700.0)
    res = telluric.fit_standard_telluric(wave, cont * true_trans, valid, airmass, sample_lut)

    assert res.applied and res.pwv_fitted
    assert abs(res.fw_o2 - fw_o2_true) < 0.25
    assert abs(res.fw_h2 - fw_h2_true) < 0.35
    assert abs(res.pwv_zenith_mm * airmass - pwv_eff_true) / pwv_eff_true < 0.06
    h2_win = (wave >= 7115.0) & (wave <= 7345.0)
    resid_pct = (true_trans[h2_win] / res.transmission[h2_win] - 1.0) * 100.0
    assert float(np.sqrt(np.mean(resid_pct ** 2))) < 0.30


def test_standard_and_hybrid_target_roundtrip_on_m_giant(sample_lut):
    """Recover standard parameters and track shifted PWV/flexure on a TiO-rich M giant."""
    wave = np.arange(6200.0, 7380.0, 1.33, dtype=np.float64)
    valid = np.ones(len(wave), dtype=bool)

    std_am = 1.25
    std_pwv = 6.0
    std_true_trans = telluric._evaluate_transmission(
        wave, std_am, std_pwv * std_am, 5.0, 0.35, 5.0, 0.35, sample_lut
    )
    std_cont = 100.0 * (1.0 - 0.12 * (wave - 6800.0) / 600.0)
    std_res = telluric.fit_standard_telluric(
        wave, std_cont * std_true_trans, valid, std_am, sample_lut
    )
    assert std_res.applied
    assert abs(std_res.pwv_zenith_mm - std_pwv) < 0.4
    assert abs(std_res.fw_o2 - 5.0) < 0.25
    assert abs(std_res.dl_o2 - 0.35) < 0.10

    prior = {
        "pwv": std_res.pwv_zenith_mm,
        "fw_o2": std_res.fw_o2,
        "dl_o2": std_res.dl_o2,
        "fw_h2": std_res.fw_h2,
        "dl_h2": std_res.dl_h2,
    }
    tgt_am = 1.55
    tgt_pwv = 7.2
    tgt_dl = 1.00
    tio_continuum = 120.0 * np.ones_like(wave)
    tio_continuum *= 1.0 - 0.45 / (1.0 + np.exp(-(wave - 7054.0) / 3.0))
    tio_continuum *= 1.0 - 0.35 / (1.0 + np.exp(-(wave - 7126.0) / 3.5))
    tio_continuum *= 1.0 + 0.30 * (wave - 7100.0) / 300.0
    tgt_true_trans = telluric._evaluate_transmission(
        wave, tgt_am, tgt_pwv * tgt_am, 5.0, tgt_dl, 5.0, tgt_dl, sample_lut
    )

    tgt_res = telluric.fit_target_telluric(
        wave, tio_continuum * tgt_true_trans, valid, tgt_am, sample_lut, prior=prior
    )
    assert tgt_res.applied
    assert abs(tgt_res.dl_o2 - tgt_dl) < 0.15
    assert abs(tgt_res.pwv_zenith_mm - tgt_pwv) < 1.0

    corrected_ratio = (tio_continuum * tgt_true_trans / tgt_res.transmission) / tio_continuum
    o2_win = (wave >= 6865.0) & (wave <= 6930.0)
    h2_win = (wave >= 7166.0) & (wave <= 7325.0)
    assert float(np.std(corrected_ratio[o2_win] - 1.0)) < 0.015
    assert float(np.std(corrected_ratio[h2_win] - 1.0)) < 0.015


def test_apply_telluric_correction_scales_flux_variance_and_mc_draws():
    """Divide observed/native flux, variance, and correlated MC draws consistently."""
    wave = np.array([6860.0, 6870.0, 6880.0, 6890.0])
    trans = np.array([1.0, 0.5, 0.8, 1.0])
    obs = _DummySpectrum(
        wave=wave,
        flux=np.array([10.0, 5.0, 8.0, 10.0]),
        variance=np.array([1.0, 0.25, 0.64, 1.0]),
        valid=np.ones(4, dtype=bool),
        metadata={
            "extraction_samples": np.vstack([np.array([10.0, 5.0, 8.0, 10.0])] * 3),
            "native_samples": np.vstack([np.array([10.0, 5.0, 8.0, 10.0])] * 3),
        },
    )
    native = (wave.copy(), obs.flux.copy(), obs.variance.copy(), obs.valid.copy(), None, obs.valid.copy(), True)
    result = telluric.TelluricResult(trans, 5.0, 5.0, 0.0, 5.0, 0.0, "standard_fit", "test.npz", True)

    corr_obs, corr_native = telluric.apply_telluric_correction(obs, native, result)
    np.testing.assert_allclose(corr_obs.flux, [10.0, 10.0, 10.0, 10.0])
    np.testing.assert_allclose(corr_obs.variance, [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(corr_obs.metadata["extraction_samples"], np.full((3, 4), 10.0))
    np.testing.assert_allclose(corr_native[1], [10.0, 10.0, 10.0, 10.0])
    np.testing.assert_allclose(corr_native[2], [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(corr_obs.metadata["native_samples"], np.full((3, 4), 10.0))


def test_time_weighted_prior_boundary_flags_and_header_cards(sample_lut):
    """Interpolate priors by JD rather than airmass, record boundary flags, and avoid VerifyWarning."""
    res_a = telluric.TelluricResult(
        np.ones(4), 4.0, 4.5, 0.1, 5.0, 0.2, "standard_fit",
        "telluric_lut_v2_z119m_T0C_fw2-9_n7_pwv95.npz", True,
        flags=("O2_GRID_HI", "PWV_BOUND", "DL_BOUND"), pwv_fitted=False,
    )
    res_b = telluric.TelluricResult(
        np.ones(4), 8.0, 5.5, 0.5, 6.0, 0.6, "standard_fit",
        "telluric_lut_v2_z119m_T0C_fw2-9_n7_pwv95.npz", True,
    )

    hdr_a, hdr_b = fits.Header({"JD": 2460000.10}), fits.Header({"JD": 2460000.30})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        telluric.write_telluric_header(hdr_a, res_a)
        telluric.write_telluric_header(hdr_b, res_b)
    assert not [w for w in caught if issubclass(w.category, fits.verify.VerifyWarning)]
    assert hdr_a["TELCORR"] is True
    assert hdr_a["TELFLAG"] == "O2_GRID_HI,PWV_BOUND,DL_BOUND"
    assert "Assumed" in hdr_a.comments["TELPWV"]
    assert hdr_b["TELFLAG"] == "NONE"
    assert "Retrieved" in hdr_b.comments["TELPWV"]

    spec_a = _DummySpectrum(np.arange(4.0), np.ones(4), np.ones(4), np.ones(4, bool), header=hdr_a)
    spec_b = _DummySpectrum(np.arange(4.0), np.ones(4), np.ones(4), np.ones(4, bool), header=hdr_b)

    front = {"telluric_prior": telluric.combine_group_prior([(spec_a, None, None)])}
    back = {"telluric_prior": telluric.combine_group_prior([(spec_b, None, None)])}

    # Even when airmass weight is clipped to -3 -> 0, target JD near back uses time weight 0.75.
    interp_jd = telluric.interpolate_prior(front, back, weight=-3.0, target_jd=2460000.25)
    assert interp_jd["pwv"] == pytest.approx(7.0)
    assert interp_jd["fw_o2"] == pytest.approx(5.25)

    # Without target_jd, gracefully falls back to clamped weight.
    interp_fallback = telluric.interpolate_prior(front, back, weight=0.25)
    assert interp_fallback["pwv"] == pytest.approx(5.0)

    # Verify default FWHM grid reaches 12 A for red-edge defocus.
    assert telluric.DEFAULT_FWHM_GRID[-1] == pytest.approx(12.0)

    # Standard fit without H2O-7200 coverage flags PWV_ASSUMED and is excluded from combine_group_prior.
    w_short = np.arange(6800.0, 7000.0, 1.5)
    res_no_h2 = telluric.fit_standard_telluric(w_short, np.ones_like(w_short), np.ones(len(w_short), bool), 3.1, sample_lut)
    assert res_no_h2.applied
    assert not res_no_h2.pwv_fitted
    assert "PWV_ASSUMED" in res_no_h2.flags
    assert "O2_GRID_HI" in res_no_h2.flags

    hdr_assumed = fits.Header({"JD": 2460000.15})
    telluric.write_telluric_header(hdr_assumed, res_no_h2)
    spec_assumed = _DummySpectrum(np.arange(4.0), np.ones(4), np.ones(4), np.ones(4, bool), header=hdr_assumed)
    assert telluric.combine_group_prior([(spec_assumed, None, None)]) is None
    # When mixed with a valid standard, the PWV_ASSUMED frame is ignored rather than poisoning the median.
    mixed = telluric.combine_group_prior([(spec_assumed, None, None), (spec_b, None, None)])
    assert mixed["pwv"] == pytest.approx(8.0)

    # Target fit without H2O-7200 coverage marks pwv_fitted=False and flags PWV_PRIOR_ONLY.
    tgt_short = telluric.fit_target_telluric(
        w_short, np.ones_like(w_short), np.ones(len(w_short), bool), 1.3, sample_lut, prior=interp_jd
    )
    assert tgt_short.applied
    assert not tgt_short.pwv_fitted
    assert "PWV_PRIOR_ONLY" in tgt_short.flags
    hdr_short = fits.Header()
    with warnings.catch_warnings(record=True) as caught_short:
        warnings.simplefilter("always")
        telluric.write_telluric_header(hdr_short, tgt_short)
    assert not [w for w in caught_short if issubclass(w.category, fits.verify.VerifyWarning)]
    assert "Prior zenith PWV" in hdr_short.comments["TELPWV"]

    # Missing prior or invalid airmass cleanly returns applied=False.
    wave = np.arange(6800.0, 7350.0, 1.5)
    skipped_prior = telluric.fit_target_telluric(
        wave, np.ones_like(wave), np.ones(len(wave), bool), 1.3, sample_lut, prior=None
    )
    assert not skipped_prior.applied
    skipped_am = telluric.fit_standard_telluric(
        wave, np.ones_like(wave), np.ones(len(wave), bool), float("nan"), sample_lut
    )
    assert not skipped_am.applied


def test_default_temperature_cache_key_and_null_config_values(tmp_path):
    """Explicit default temperature and null YAML overrides share one cache key cleanly."""
    cfg_omitted = {
        "elevation": 119.0,
        "Telluric": {
            "lut_cache_dir": str(tmp_path),
            "fwhm_grid": [3.0, 5.0],
        },
    }
    cfg_explicit_and_nulls = {
        "elevation": 119.0,
        "Telluric": {
            "lut_cache_dir": str(tmp_path),
            "pressure_hpa": None,
            "temperature_c": 0.0,
            "fwhm_grid": [3.0, 5.0],
            "o2_x_grid": None,
            "h2o_pwv_grid": None,
            "transmission_floor": None,
            "pwv_prior_rel_bound": None,
            "dl_prior_bound_A": None,
        },
    }
    p1 = telluric.ensure_telluric_lut(cfg_omitted)
    p2 = telluric.ensure_telluric_lut(cfg_explicit_and_nulls)
    assert p1 == p2
    assert "T0C" in p1.name

    lut = telluric.load_telluric_lut(p1)
    wave = np.arange(6800.0, 7350.0, 1.5)
    valid = np.ones(len(wave), dtype=bool)
    res_std = telluric.fit_standard_telluric(wave, np.ones_like(wave), valid, 1.2, lut, config=cfg_explicit_and_nulls)
    assert res_std.applied
    prior = {"pwv": 5.0, "fw_o2": 5.0, "dl_o2": 0.0, "fw_h2": 5.0, "dl_h2": 0.0}
    res_tgt = telluric.fit_target_telluric(
        wave, np.ones_like(wave), valid, 1.2, lut, prior=prior, config=cfg_explicit_and_nulls
    )
    assert res_tgt.applied
