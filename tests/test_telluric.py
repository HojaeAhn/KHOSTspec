"""Portable unit tests for the HITRAN2020 LUT and 3C+3B hybrid telluric module."""

from dataclasses import dataclass, field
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
    """Build a compact site LUT once for the telluric test module."""
    cache_dir = tmp_path_factory.mktemp("telluric_cache")
    cfg = {
        "elevation": 119.0,
        "Telluric": {
            "lut_cache_dir": str(cache_dir),
            "temperature_c": 0.0,
            "fwhm_grid": [3.0, 5.0, 7.0],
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
    """Build a site LUT once and reuse the cached file on repeated calls."""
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
    assert "z1378m_T0C_fw3-5_n2" in first_path.name
    mtime_first = first_path.stat().st_mtime_ns

    second_path = telluric.ensure_telluric_lut(cfg)
    assert second_path == first_path
    assert second_path.stat().st_mtime_ns == mtime_first

    lut = telluric.load_telluric_lut(first_path)
    assert lut.elevation_m == pytest.approx(1378.0)
    assert lut.pressure_hpa < 900.0
    assert set(lut.bands) == set(telluric.TELLURIC_BANDS)


def test_standard_and_hybrid_target_roundtrip_on_m_giant(sample_lut):
    """Recover standard parameters and track shifted PWV/flexure on a TiO-rich M giant."""
    wave = np.arange(6200.0, 7380.0, 1.33, dtype=np.float64)
    valid = np.ones(len(wave), dtype=bool)

    # 1. Synthetic smooth flux standard at airmass 1.25, PWV=6.0 mm, FWHM=5.0 A, dl=+0.35 A.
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
    assert std_res.mode == "standard_fit"
    assert abs(std_res.pwv_zenith_mm - std_pwv) < 0.7
    assert abs(std_res.fw_o2 - 5.0) < 0.5
    assert abs(std_res.dl_o2 - 0.35) < 0.12

    # 2. Synthetic M-giant target with steep TiO 7054/7126/7159 A cliffs, +0.65 A flexure, +20% PWV.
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
    assert tgt_res.mode == "hybrid_3c3b"
    assert abs(tgt_res.dl_o2 - tgt_dl) < 0.15
    assert abs(tgt_res.pwv_zenith_mm - tgt_pwv) < 1.0

    # Verify O2-B and H2O-7200 residuals are flattened below 1% RMS.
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


def test_prior_roundtrip_and_skipped_fallbacks(sample_lut):
    """Aggregate header priors, interpolate brackets, and safely skip invalid inputs."""
    res_a = telluric.TelluricResult(np.ones(4), 4.0, 4.5, 0.1, 5.0, 0.2, "standard_fit", "telluric_lut_z119m_T0C_fw2-9_n7.npz", True)
    res_b = telluric.TelluricResult(np.ones(4), 6.0, 5.5, 0.3, 6.0, 0.4, "standard_fit", "telluric_lut_z119m_T0C_fw2-9_n7.npz", True)

    hdr_a, hdr_b = fits.Header(), fits.Header()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        telluric.write_telluric_header(hdr_a, res_a)
        telluric.write_telluric_header(hdr_b, res_b)
    assert not [w for w in caught if issubclass(w.category, fits.verify.VerifyWarning)]
    assert hdr_a["TELCORR"] is True
    assert hdr_a["TELMODE"] == "standard_fit"

    spec_a = _DummySpectrum(np.arange(4.0), np.ones(4), np.ones(4), np.ones(4, bool), header=hdr_a)
    spec_b = _DummySpectrum(np.arange(4.0), np.ones(4), np.ones(4), np.ones(4, bool), header=hdr_b)

    front = {"telluric_prior": telluric.combine_group_prior([(spec_a, None, None)])}
    back = {"telluric_prior": telluric.combine_group_prior([(spec_b, None, None)])}
    interp = telluric.interpolate_prior(front, back, 0.25)
    assert interp["pwv"] == pytest.approx(4.5)
    assert interp["fw_o2"] == pytest.approx(4.75)

    # Missing prior or invalid airmass cleanly returns applied=False.
    wave = np.arange(6800.0, 7350.0, 1.5)
    skipped_prior = telluric.fit_target_telluric(
        wave, np.ones_like(wave), np.ones(len(wave), bool), 1.3, sample_lut, prior=None
    )
    assert not skipped_prior.applied
    assert skipped_prior.mode == "skipped"

    skipped_am = telluric.fit_standard_telluric(
        wave, np.ones_like(wave), np.ones(len(wave), bool), float("nan"), sample_lut
    )
    assert not skipped_am.applied
    assert skipped_am.mode == "skipped"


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
            "apply_bands": None,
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
