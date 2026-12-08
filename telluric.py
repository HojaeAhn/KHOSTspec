"""Site-aware HITRAN2020 telluric LUT and hybrid correction for KHOSTspec.

This module implements the site-portable optical telluric workflow validated on
KHAO spectra (O9V-G0V flux standards and M3 III symbiotic T CrB):

1. Automatically builds and caches an observatory- and instrument-specific
   continuous full-range transmission lookup table (``.npz``) from the bundled
   compact HITRAN2020 line list (``hitran_telluric_lines.csv.gz``) using exact
   multi-layer Voigt profiles with ``25 cm^-1`` wings and hydrostatic midpoint
   layer pressures.
2. Jointly fits atmospheric and LSF parameters ``(PWV, fw_o2, dl_o2, fw_h2,
   dl_h2)`` on each bracketing flux standard before response-spline generation
   (:func:`fit_standard_telluric`), interpolating FWHM continuously between LUT
   knots and coupling ``H2O`` absorption inside the ``O2-B`` window.
3. Transfers the time-interpolated standard-star prior to each science target,
   refining wavelength flexure on the ``O2-B`` core plus bounded ``PWV`` drift
   via a TiO-immune ``+/-16 A`` log high-pass filter on ``7166-7325 A``
   (:func:`fit_target_telluric`).
4. Evaluates a continuous, step-free transmission curve across the full optical
   line-list span (``O2`` 6245-7040 A, ``H2O`` 5856-7447 A) and divides flux,
   marginal variance, and correlated A+C Monte Carlo draws consistently.
"""

from __future__ import annotations

import gzip
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import voigt_profile

__all__ = [
    "TelluricLUT",
    "TelluricResult",
    "default_line_list_path",
    "load_hitran_lines",
    "build_telluric_lut",
    "ensure_telluric_lut",
    "load_telluric_lut",
    "fit_standard_telluric",
    "fit_target_telluric",
    "apply_telluric_correction",
    "extract_header_jd",
    "combine_group_prior",
    "interpolate_prior",
    "write_telluric_header",
]

# Physical and spectroscopic constants.
C_MS = 299792458.0          # Speed of light in vacuum [m s^-1].
C2_HITRAN = 1.4387769       # Second radiation constant hc / kB [cm K].
T_REF_HITRAN = 296.0        # HITRAN reference temperature [K].
N_O2_SEA_LEVEL = 4.504e24   # Zenith O2 column density at 1 atm [molecules cm^-2].
N_H2O_PER_MM = 3.3428e21    # H2O column density per 1.0 mm PWV [molecules cm^-2].
SCALE_HEIGHT_M = 8435.0     # Atmospheric pressure scale height [m].
WING_CUTOFF_CM1 = 25.0      # LBLRTM-convention line wing half-span [cm^-1].
LUT_FORMAT_VERSION = 2      # Cache schema version for continuous full-range LUTs.

SQRT_2LN2 = math.sqrt(2.0 * math.log(2.0))

# Default LUT parameter grids covering high-humidity summer nights and red-edge defocus.
DEFAULT_O2_X_GRID = (0.5, 0.8, 1.0, 1.25, 1.55, 1.9, 2.3, 2.8)
DEFAULT_H2O_PWV_GRID = (0.0, 1.0, 2.5, 5.0, 8.5, 13.0, 19.0, 27.0, 38.0, 52.0, 72.0, 95.0)
DEFAULT_FWHM_GRID = (2.0, 3.0, 4.0, 5.0, 6.2, 7.5, 9.0, 10.5, 12.0)

# Continuous full-range synthesis grids covering the entire bundled HITRAN2020 table:
#   species -> (nu_lo_cm1, nu_hi_cm1, dnu_cm1, mass_amu, q_exp)
SPECIES_GRIDS: Dict[str, Tuple[float, float, float, float, float]] = {
    "o2":  (14190.0, 16020.0, 0.008, 31.99,  1.0),
    "h2o": (13415.0, 17085.0, 0.015, 18.015, 1.5),
}

# Wavelength anchors for smooth continuous (FWHM, dl) interpolation across optical red.
ANCHOR_O2_A = 6896.5
ANCHOR_H2O_A = 7237.5

_LUT_MEM_CACHE: Dict[str, "TelluricLUT"] = {}


@dataclass(frozen=True)
class TelluricLUT:
    """Pre-computed site- and instrument-specific continuous telluric LUT.

    Attributes
    ----------
    path : pathlib.Path
        Resolved filesystem path of the cached ``.npz`` LUT file.
    elevation_m : float
        Observatory elevation above sea level in metres.
    pressure_hpa : float
        Effective surface pressure in hPa used during synthesis.
    temperature_c : float
        Nominal surface temperature in degrees Celsius used during synthesis.
    o2_x_grid : numpy.ndarray
        Sorted airmass grid for the continuous ``O2`` transmission cube.
    h2o_pwv_grid : numpy.ndarray
        Sorted effective water-vapor grid ``PWV * airmass`` in mm.
    fwhm_grid : numpy.ndarray
        Sorted instrumental LSF FWHM grid in Angstrom.
    w_o2 : numpy.ndarray
        Topocentric air wavelength grid in Angstrom for ``O2`` (6245-7040 A).
    cube_o2 : numpy.ndarray
        ``O2`` transmission cube of shape ``(n_fwhm, n_x, len(w_o2))``.
    w_h2o : numpy.ndarray
        Topocentric air wavelength grid in Angstrom for ``H2O`` (5856-7447 A).
    cube_h2o : numpy.ndarray
        ``H2O`` transmission cube of shape ``(n_fwhm, n_pwv, len(w_h2o))``.
    """

    path: Path
    elevation_m: float
    pressure_hpa: float
    temperature_c: float
    o2_x_grid: np.ndarray
    h2o_pwv_grid: np.ndarray
    fwhm_grid: np.ndarray
    w_o2: np.ndarray
    cube_o2: np.ndarray
    w_h2o: np.ndarray
    cube_h2o: np.ndarray


@dataclass(frozen=True)
class TelluricResult:
    """Telluric fit summary, provenance flags, and transmission vector.

    Attributes
    ----------
    transmission : numpy.ndarray
        Deterministic atmospheric transmission on the input wavelength grid.
    pwv_zenith_mm : float
        Zenith precipitable water vapor in mm (retrieved or assumed).
    fw_o2 : float
        Adopted ``O2-B`` LSF FWHM in Angstrom.
    dl_o2 : float
        Adopted topocentric wavelength shift at ``O2-B`` in Angstrom.
    fw_h2 : float
        Adopted ``H2O-7200`` LSF FWHM in Angstrom.
    dl_h2 : float
        Adopted topocentric wavelength shift at ``H2O-7200`` in Angstrom.
    mode : str
        Internal provenance label (``"standard_fit"``, ``"target_fit"``, or ``"skipped"``).
    lut_name : str
        Basename of the LUT file used to synthesize ``transmission``.
    applied : bool
        ``True`` when telluric division should be applied; ``False`` if skipped.
    flags : tuple of str
        Boundary-clipping or fit-caveat flags (empty tuple when nominal).
    pwv_fitted : bool
        ``True`` when ``pwv_zenith_mm`` was fitted to spectrum/prior data;
        ``False`` when an assumed fallback value was substituted.
    """

    transmission: np.ndarray
    pwv_zenith_mm: float
    fw_o2: float
    dl_o2: float
    fw_h2: float
    dl_h2: float
    mode: str
    lut_name: str
    applied: bool = True
    flags: Tuple[str, ...] = ()
    pwv_fitted: bool = True


# =============================================================================
# 1. HITRAN2020 Line Loading and Site-Specific Continuous LUT Caching
# =============================================================================

def default_line_list_path() -> Path:
    """Return the default path to the bundled HITRAN2020 line list.

    Returns
    -------
    pathlib.Path
        Expected path to ``hitran_telluric_lines.csv.gz`` next to this module.
    """
    return Path(__file__).resolve().parent / "hitran_telluric_lines.csv.gz"


def load_hitran_lines(line_list_path: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Load compact HITRAN2020 ``O2`` and ``H2O`` spectroscopic line tables.

    Parameters
    ----------
    line_list_path : pathlib.Path or None, optional
        Path to ``hitran_telluric_lines.csv.gz`` (or uncompressed CSV). When
        ``None``, :func:`default_line_list_path` is used.

    Returns
    -------
    o2_lines : numpy.ndarray
        Array of shape ``(N_o2, 8)`` for HITRAN molecule ID 7 (``O2``).
    h2o_lines : numpy.ndarray
        Array of shape ``(N_h2o, 8)`` for HITRAN molecule ID 1 (``H2O``).

    Raises
    ------
    FileNotFoundError
        If the line-list file does not exist.
    """
    path = Path(line_list_path) if line_list_path is not None else default_line_list_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Compact HITRAN2020 line list not found: {path}. "
            "Place hitran_telluric_lines.csv.gz beside telluric.py or set Telluric.line_list_path."
        )
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii") as stream:
        data_lines = [
            line for line in stream
            if line.strip() and not line.startswith("#") and not line.startswith("mol,")
        ]
    rows = np.loadtxt(data_lines, delimiter=",")
    if rows.ndim == 1:
        rows = rows[None, :]
    # Columns: 0=mol, 1=iso, 2=nu0, 3=S0, 4=gair, 5=el, 6=nair, 7=dair.
    return rows[rows[:, 0] == 7], rows[rows[:, 0] == 1]


def _build_atmosphere_layers(
    elevation_m: float,
    pressure_hpa: Optional[float],
    temperature_c: float,
) -> Tuple[float, float, list, list]:
    """Construct hydrostatic multi-layer ``O2`` and ``H2O`` profiles.

    For well-mixed ``O2``, column fractions ``(0.28, 0.26, 0.22, 0.15, 0.09)``
    partition ``p / p0`` across boundaries ``1 -> 0.72 -> 0.46 -> 0.24 -> 0.09 -> 0``
    with exact hydrostatic layer midpoint pressures ``(0.86, 0.59, 0.35, 0.165,
    0.045)``, giving a column-weighted mean pressure of exactly ``0.500 * p0``.

    Parameters
    ----------
    elevation_m : float
        Site elevation in metres.
    pressure_hpa : float or None
        Optional explicit surface pressure in hPa. When ``None``, pressure is
        derived hydrostatically from ``elevation_m``.
    temperature_c : float
        Nominal surface temperature in degrees Celsius.

    Returns
    -------
    pressure_eff_hpa : float
        Effective surface pressure in hPa.
    n_o2_zenith : float
        Zenith ``O2`` column density above the site in ``molecules cm^-2``.
    o2_layers : list of tuple
        Five hydrostatic midpoint ``(weight, p_atm, temp_k)`` tuples for ``O2``.
    h2o_layers : list of tuple
        Four lower-troposphere ``(weight, p_atm, temp_k)`` tuples for ``H2O``.
    """
    if pressure_hpa is not None and math.isfinite(pressure_hpa) and pressure_hpa > 100.0:
        p0_atm = float(pressure_hpa) / 1013.25
    else:
        p0_atm = math.exp(-float(elevation_m) / SCALE_HEIGHT_M)
    t0_k = 273.15 + float(temperature_c)

    # Well-mixed O2 (scale height ~8.4 km) with exact hydrostatic layer midpoints.
    o2_fracs = ((0.28, 0.86), (0.26, 0.59), (0.22, 0.35), (0.15, 0.165), (0.09, 0.045))
    o2_layers = [
        (wf, p0_atm * pf, max(217.0, t0_k - 6.5 * (-8.435 * math.log(pf))))
        for wf, pf in o2_fracs
    ]
    # Tropospheric H2O (scale height ~2.2 km; mean pressure fraction 0.799 vs 0.793 exact).
    h2o_fracs = ((0.45, 0.93), (0.30, 0.79), (0.17, 0.63), (0.08, 0.46))
    h2o_layers = [
        (wf, p0_atm * pf, max(220.0, t0_k - 6.5 * (-8.435 * math.log(pf))))
        for wf, pf in h2o_fracs
    ]
    return p0_atm * 1013.25, N_O2_SEA_LEVEL * p0_atm, o2_layers, h2o_layers


def _wavenumber_to_air_wavelength(nu_cm1: np.ndarray) -> np.ndarray:
    """Convert vacuum wavenumber in ``cm^-1`` to standard air wavelength in Angstrom.

    Uses the standard Edlen dispersion formula for dry air at STP.

    Parameters
    ----------
    nu_cm1 : numpy.ndarray
        Vacuum wavenumber grid in ``cm^-1``.

    Returns
    -------
    numpy.ndarray
        Corresponding air wavelengths in Angstrom.
    """
    lam_vac = 1e8 / nu_cm1
    s2 = (1e4 / lam_vac) ** 2
    n_air = 1.0 + 0.0000834254 + 0.02406147 / (130.0 - s2) + 0.00015998 / (38.9 - s2)
    return lam_vac / n_air


def _compute_optical_depth(
    lines: np.ndarray,
    layers: Sequence[Tuple[float, float, float]],
    col_density: float,
    nu_lo: float,
    nu_hi: float,
    dnu: float,
    mass_amu: float,
    q_exp: float,
    wing_cm1: float = WING_CUTOFF_CM1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize alias-free multi-layer exact Voigt optical depth ``tau(w_air)``.

    Evaluates exact unit-integral Voigt profiles via
    :func:`scipy.special.voigt_profile` out to ``+/-wing_cm1`` (default
    ``25 cm^-1``) for every line inside the spectral span plus wing margin.

    Parameters
    ----------
    lines : numpy.ndarray
        HITRAN line table for a single molecular species.
    layers : sequence of tuple
        Atmospheric layers ``(weight_fraction, pressure_atm, temperature_K)``.
    col_density : float
        Total reference zenith column density in ``molecules cm^-2``.
    nu_lo, nu_hi : float
        Vacuum wavenumber interval bounds in ``cm^-1``.
    dnu : float
        Fine wavenumber sampling step in ``cm^-1`` (e.g. ``0.008`` for ``O2``).
    mass_amu : float
        Molecular mass in atomic mass units for Doppler broadening.
    q_exp : float
        Partition-function temperature scaling exponent (``1.0`` linear, ``1.5`` nonlinear).
    wing_cm1 : float, optional
        Symmetric line-wing evaluation half-width in ``cm^-1`` (default ``25.0``).

    Returns
    -------
    w_air : numpy.ndarray
        Ascending air wavelength grid in Angstrom.
    tau : numpy.ndarray
        Integrated optical depth corresponding to ``w_air``.
    """
    npts = int(round((nu_hi - nu_lo) / dnu)) + 1
    nu_grid = nu_lo + np.arange(npts, dtype=np.float64) * dnu
    tau = np.zeros(npts, dtype=np.float64)

    sub = lines[(lines[:, 2] >= nu_lo - wing_cm1) & (lines[:, 2] <= nu_hi + wing_cm1)]
    if len(sub) == 0:
        return _wavenumber_to_air_wavelength(nu_grid)[::-1].copy(), tau[::-1].copy()

    nu0, s0, gair, el, nair, dair = (
        sub[:, 2], sub[:, 3], sub[:, 4], sub[:, 5], sub[:, 6], sub[:, 7]
    )
    dop_const = 3.58116e-7 / math.sqrt(mass_amu)

    for wf, p_atm, temp_k in layers:
        n_lay = col_density * wf
        q_rat = (T_REF_HITRAN / temp_k) ** q_exp
        d_inv_t = (1.0 / temp_k) - (1.0 / T_REF_HITRAN)
        t_rat = T_REF_HITRAN / temp_k
        sqrt_t = math.sqrt(temp_k)

        amp = s0 * q_rat * np.exp(-C2_HITRAN * el * d_inv_t) * n_lay
        keep = amp >= 1e-6
        if not np.any(keep):
            continue

        nc_arr = nu0[keep] + dair[keep] * p_atm
        gl_arr = np.maximum(1e-4, gair[keep] * p_atm * (t_rat ** nair[keep]))
        # voigt_profile takes Gaussian sigma = Doppler HWHM / sqrt(2 ln 2).
        sd_arr = (dop_const * nc_arr * sqrt_t) / SQRT_2LN2
        amp_arr = amp[keep]

        j0_arr = np.maximum(0, np.floor((nc_arr - wing_cm1 - nu_lo) / dnu).astype(np.int64))
        j1_arr = np.minimum(npts - 1, np.ceil((nc_arr + wing_cm1 - nu_lo) / dnu).astype(np.int64))
        for k in range(len(nc_arr)):
            j0, j1 = int(j0_arr[k]), int(j1_arr[k])
            if j1 < j0:
                continue
            dx = nu_grid[j0:j1 + 1] - nc_arr[k]
            tau[j0:j1 + 1] += amp_arr[k] * voigt_profile(dx, sd_arr[k], gl_arr[k])

    return _wavenumber_to_air_wavelength(nu_grid)[::-1].copy(), tau[::-1].copy()


def _convolve_to_lut_grid(
    w_hi: np.ndarray,
    t_hi: np.ndarray,
    w_out: np.ndarray,
    fwhm_grid: np.ndarray,
    fine_step: float = 0.05,
) -> np.ndarray:
    """Bin high-resolution transmission onto a fine uniform grid and convolve.

    Boxcar bin-averaging is applied strictly *after* ``exp(-tau)`` to prevent
    narrow-line core aliasing before Gaussian LSF smoothing.

    Parameters
    ----------
    w_hi : numpy.ndarray
        Ascending high-resolution air wavelength grid in Angstrom.
    t_hi : numpy.ndarray
        High-resolution atmospheric transmission ``exp(-tau)``.
    w_out : numpy.ndarray
        Coarser output LUT wavelength grid in Angstrom.
    fwhm_grid : numpy.ndarray
        Gaussian LSF FWHM knots in Angstrom.
    fine_step : float, optional
        Uniform intermediate bin width in Angstrom (default ``0.05``).

    Returns
    -------
    numpy.ndarray
        Array of shape ``(len(fwhm_grid), len(w_out))`` in ``float32``.
    """
    w_min = float(w_hi[0])
    w_max = float(w_hi[-1])
    n_fine = int(math.ceil((w_max - w_min) / fine_step)) + 1
    w_fine = w_min + np.arange(n_fine, dtype=np.float64) * fine_step

    idx = np.clip(np.round((w_hi - w_min) / fine_step).astype(np.int64), 0, n_fine - 1)
    counts = np.bincount(idx, minlength=n_fine).astype(np.float64)
    sums = np.bincount(idx, weights=t_hi, minlength=n_fine)
    has_pts = counts > 0
    if np.all(has_pts):
        t_fine = sums / counts
    else:
        t_fine = np.interp(w_fine, w_fine[has_pts], sums[has_pts] / counts[has_pts])

    out = np.empty((len(fwhm_grid), len(w_out)), dtype=np.float32)
    for k, fw in enumerate(fwhm_grid):
        sigma_px = (float(fw) / 2.354820045) / fine_step
        convolved = gaussian_filter1d(t_fine, sigma=sigma_px, mode="nearest")
        out[k] = np.interp(w_out, w_fine, convolved).astype(np.float32)
    return out


def build_telluric_lut(
    output_path: Path,
    elevation_m: float = 119.0,
    pressure_hpa: Optional[float] = None,
    temperature_c: float = 0.0,
    fwhm_grid: Sequence[float] = DEFAULT_FWHM_GRID,
    o2_x_grid: Sequence[float] = DEFAULT_O2_X_GRID,
    h2o_pwv_grid: Sequence[float] = DEFAULT_H2O_PWV_GRID,
    line_list_path: Optional[Path] = None,
) -> Path:
    """Synthesize and atomically write a continuous site-specific ``.npz`` LUT.

    Synthesizes continuous full-range ``O2`` (``6245-7040 A``) and ``H2O``
    (``5856-7447 A``) transmission cubes so downstream correction has no
    artificial band-window steps.

    Parameters
    ----------
    output_path : pathlib.Path
        Destination ``.npz`` path. Parent directories are created automatically.
    elevation_m : float, optional
        Observatory elevation in metres (default ``119.0`` for KHAO).
    pressure_hpa : float or None, optional
        Explicit surface pressure in hPa; overrides hydrostatic ``elevation_m``.
    temperature_c : float, optional
        Nominal surface temperature in degrees Celsius (default ``0.0``).
    fwhm_grid : sequence of float, optional
        Instrumental FWHM knots in Angstrom.
    o2_x_grid : sequence of float, optional
        Airmass knots for the continuous ``O2`` transmission cube.
    h2o_pwv_grid : sequence of float, optional
        Effective water-vapor knots ``PWV * airmass`` in mm.
    line_list_path : pathlib.Path or None, optional
        Path to the bundled HITRAN2020 compact line table.

    Returns
    -------
    pathlib.Path
        Path to the newly written ``.npz`` LUT file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    o2_lines, h2o_lines = load_hitran_lines(line_list_path)
    p_eff_hpa, n_o2_zen, o2_layers, h2o_layers = _build_atmosphere_layers(
        elevation_m, pressure_hpa, temperature_c
    )

    fw_arr = np.asarray(sorted(float(x) for x in fwhm_grid), dtype=np.float32)
    x_arr = np.asarray(sorted(float(x) for x in o2_x_grid), dtype=np.float32)
    p_arr = np.asarray(sorted(float(x) for x in h2o_pwv_grid), dtype=np.float32)

    # Continuous full-range O2 optical depth and LUT cube.
    nu_lo_o2, nu_hi_o2, dnu_o2, mass_o2, q_o2 = SPECIES_GRIDS["o2"]
    w_o2_hi, tau_o2 = _compute_optical_depth(
        o2_lines, o2_layers, n_o2_zen, nu_lo_o2, nu_hi_o2, dnu_o2, mass_o2, q_o2
    )
    w_o2_out = np.round(
        np.arange(math.ceil(float(w_o2_hi[0]) + 4.5), math.floor(float(w_o2_hi[-1]) - 4.5) + 1e-6, 0.35), 2
    ).astype(np.float64)
    cube_o2 = np.empty((len(fw_arr), len(x_arr), len(w_o2_out)), dtype=np.float32)
    for ix, x_am in enumerate(x_arr):
        cube_o2[:, ix, :] = _convolve_to_lut_grid(w_o2_hi, np.exp(-float(x_am) * tau_o2), w_o2_out, fw_arr)

    # Continuous full-range H2O optical depth and LUT cube.
    nu_lo_h2, nu_hi_h2, dnu_h2, mass_h2, q_h2 = SPECIES_GRIDS["h2o"]
    w_h2_hi, tau_h2 = _compute_optical_depth(
        h2o_lines, h2o_layers, N_H2O_PER_MM, nu_lo_h2, nu_hi_h2, dnu_h2, mass_h2, q_h2
    )
    w_h2_out = np.round(
        np.arange(math.ceil(float(w_h2_hi[0]) + 4.5), math.floor(float(w_h2_hi[-1]) - 4.5) + 1e-6, 0.35), 2
    ).astype(np.float64)
    cube_h2 = np.empty((len(fw_arr), len(p_arr), len(w_h2_out)), dtype=np.float32)
    for ip, pwv_eff in enumerate(p_arr):
        cube_h2[:, ip, :] = _convolve_to_lut_grid(w_h2_hi, np.exp(-float(pwv_eff) * tau_h2), w_h2_out, fw_arr)

    payload: Dict[str, np.ndarray] = {
        "format_version": np.array(LUT_FORMAT_VERSION, dtype=np.int32),
        "elevation_m": np.array(float(elevation_m), dtype=np.float64),
        "pressure_hpa": np.array(float(p_eff_hpa), dtype=np.float64),
        "temperature_c": np.array(float(temperature_c), dtype=np.float64),
        "fwhm_grid": fw_arr,
        "o2_x_grid": x_arr,
        "h2o_pwv_grid": p_arr,
        "w_o2": w_o2_out,
        "cube_o2": cube_o2,
        "w_h2o": w_h2_out,
        "cube_h2o": cube_h2,
    }

    # Atomic replace avoids partial reads and transient Windows indexer locks.
    tmp_path = output_path.with_name(f"{output_path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp_path, **payload)
    for attempt in range(7):
        try:
            tmp_path.replace(output_path)
            break
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 6:
                raise
            time.sleep(0.02 * (2 ** attempt))
    return output_path


def ensure_telluric_lut(config: Mapping, line_list_path: Optional[Path] = None) -> Path:
    """Return the cached LUT path for ``config``, building it once if absent.

    Call once in the main controller process before launching worker pools so
    concurrent workers never race on cache creation.

    Parameters
    ----------
    config : mapping
        Parsed KHOSTspec YAML configuration mapping (reads top-level
        ``elevation`` and optional ``Telluric`` section).
    line_list_path : pathlib.Path or None, optional
        Optional override path to ``hitran_telluric_lines.csv.gz``.

    Returns
    -------
    pathlib.Path
        Resolved path to the ready-to-use ``.npz`` telluric LUT.
    """
    tcfg = dict(config.get("Telluric") or {})
    explicit = tcfg.get("lut_path")
    if explicit:
        explicit_path = Path(explicit).expanduser().resolve()
        if explicit_path.is_file():
            return explicit_path

    elev_raw = tcfg.get("elevation")
    if elev_raw is None:
        elev_raw = config.get("elevation")
    elevation_m = float(elev_raw) if elev_raw is not None else 119.0
    pressure_raw = tcfg.get("pressure_hpa")
    pressure_hpa = float(pressure_raw) if pressure_raw is not None else None
    temp_raw = tcfg.get("temperature_c")
    # Round nominal temperature to 10 C steps consistently whether explicit or defaulted.
    temp_base = float(temp_raw) if temp_raw is not None else 0.0
    temp_c = float(round(temp_base / 10.0) * 10.0)
    fwhm_grid = tuple(sorted(float(x) for x in (tcfg.get("fwhm_grid") or DEFAULT_FWHM_GRID)))
    o2_x_grid = tuple(sorted(float(x) for x in (tcfg.get("o2_x_grid") or DEFAULT_O2_X_GRID)))
    h2o_pwv_grid = tuple(sorted(float(x) for x in (tcfg.get("h2o_pwv_grid") or DEFAULT_H2O_PWV_GRID)))

    cache_cfg = tcfg.get("lut_cache_dir")
    if cache_cfg:
        cache_dir = Path(cache_cfg).expanduser().resolve()
    else:
        cache_dir = Path(__file__).resolve().parent / "telluric_cache"
    p_tag = f"p{int(round(pressure_hpa))}" if pressure_hpa is not None else f"z{int(round(elevation_m))}m"
    fw_tag = f"fw{fwhm_grid[0]:g}-{fwhm_grid[-1]:g}_n{len(fwhm_grid)}"
    pwv_tag = f"pwv{h2o_pwv_grid[-1]:g}"
    lut_path = cache_dir / f"telluric_lut_v{LUT_FORMAT_VERSION}_{p_tag}_T{int(round(temp_c))}C_{fw_tag}_{pwv_tag}.npz"

    if not lut_path.is_file():
        ll_path = tcfg.get("line_list_path", line_list_path)
        build_telluric_lut(
            lut_path,
            elevation_m=elevation_m,
            pressure_hpa=pressure_hpa,
            temperature_c=temp_c,
            fwhm_grid=fwhm_grid,
            o2_x_grid=o2_x_grid,
            h2o_pwv_grid=h2o_pwv_grid,
            line_list_path=Path(ll_path) if ll_path else None,
        )
    return lut_path


def load_telluric_lut(lut_path: Path) -> TelluricLUT:
    """Load a continuous ``.npz`` telluric LUT with per-process in-memory caching.

    Parameters
    ----------
    lut_path : pathlib.Path
        Path to a LUT created by :func:`build_telluric_lut`.

    Returns
    -------
    TelluricLUT
        Loaded immutable LUT dataclass cached for subsequent calls in this process.

    Raises
    ------
    ValueError
        If the archive does not match the current continuous full-range LUT schema.
    """
    resolved = str(Path(lut_path).resolve())
    cached = _LUT_MEM_CACHE.get(resolved)
    if cached is not None:
        return cached
    with np.load(resolved) as archive:
        if "w_o2" not in archive or "cube_o2" not in archive or "w_h2o" not in archive or "cube_h2o" not in archive:
            raise ValueError(
                f"Incompatible telluric LUT schema in {resolved}; rebuild with build_telluric_lut()."
            )
        lut = TelluricLUT(
            path=Path(resolved),
            elevation_m=float(archive["elevation_m"]),
            pressure_hpa=float(archive["pressure_hpa"]),
            temperature_c=float(archive["temperature_c"]),
            o2_x_grid=np.asarray(archive["o2_x_grid"], dtype=np.float64),
            h2o_pwv_grid=np.asarray(archive["h2o_pwv_grid"], dtype=np.float64),
            fwhm_grid=np.asarray(archive["fwhm_grid"], dtype=np.float64),
            w_o2=np.asarray(archive["w_o2"], dtype=np.float64),
            cube_o2=np.asarray(archive["cube_o2"], dtype=np.float64),
            w_h2o=np.asarray(archive["w_h2o"], dtype=np.float64),
            cube_h2o=np.asarray(archive["cube_h2o"], dtype=np.float64),
        )
    _LUT_MEM_CACHE[resolved] = lut
    return lut


# =============================================================================
# 2. Continuous LUT Interpolation and Joint / Hybrid Telluric Fitting
# =============================================================================

def _bracket_grid_index(grid: np.ndarray, value: float) -> Tuple[int, int, float]:
    """Locate linear-interpolation indices and weight for ``value`` in ``grid``.

    Parameters
    ----------
    grid : numpy.ndarray
        Strictly ascending 1D coordinate array.
    value : float
        Query coordinate (clamped to grid bounds).

    Returns
    -------
    i0, i1 : int
        Lower and upper bracketing indices.
    weight : float
        Fractional weight on ``i1`` in ``[0, 1]``.
    """
    if value <= grid[0]:
        return 0, 0, 0.0
    if value >= grid[-1]:
        last = len(grid) - 1
        return last, last, 0.0
    j = int(np.searchsorted(grid, value) - 1)
    return j, j + 1, float((value - grid[j]) / (grid[j + 1] - grid[j]))


def _interpolate_column_slice(
    lut: TelluricLUT,
    species: str,
    column_val: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate a species LUT cube along the column axis for all FWHM knots.

    Parameters
    ----------
    lut : TelluricLUT
        Loaded continuous telluric lookup table.
    species : {"o2", "h2o"}
        Absorbing molecular species.
    column_val : float
        Airmass (for ``"o2"``) or effective ``PWV * airmass`` in mm (for ``"h2o"``).

    Returns
    -------
    wave : numpy.ndarray
        Species LUT wavelength grid in Angstrom.
    slice_2d : numpy.ndarray
        Array of shape ``(len(lut.fwhm_grid), len(wave))`` interpolated at ``column_val``.
    """
    if species == "o2":
        wave, cube, axis = lut.w_o2, lut.cube_o2, lut.o2_x_grid
    else:
        wave, cube, axis = lut.w_h2o, lut.cube_h2o, lut.h2o_pwv_grid
    vi0, vi1, vt = _bracket_grid_index(axis, column_val)
    if vi0 == vi1:
        return wave, cube[:, vi0, :]
    return wave, (1.0 - vt) * cube[:, vi0, :] + vt * cube[:, vi1, :]


def _interpolate_lut_profile(
    lut: TelluricLUT,
    species: str,
    column_val: float,
    fwhm: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinearly interpolate a continuous 1D transmission profile in ``(fwhm, column_val)``.

    Parameters
    ----------
    lut : TelluricLUT
        Loaded continuous telluric lookup table.
    species : {"o2", "h2o"}
        Absorbing molecular species.
    column_val : float
        Airmass (for ``"o2"``) or effective ``PWV * airmass`` in mm (for ``"h2o"``).
    fwhm : float
        Instrumental LSF FWHM in Angstrom (continuously interpolated between knots).

    Returns
    -------
    wave : numpy.ndarray
        LUT topocentric wavelength grid in Angstrom.
    profile : numpy.ndarray
        Interpolated full-range transmission profile on ``wave``.
    """
    if species == "o2":
        wave, cube, axis = lut.w_o2, lut.cube_o2, lut.o2_x_grid
    else:
        wave, cube, axis = lut.w_h2o, lut.cube_h2o, lut.h2o_pwv_grid
    fi0, fi1, ft = _bracket_grid_index(lut.fwhm_grid, fwhm)
    vi0, vi1, vt = _bracket_grid_index(axis, column_val)

    if fi0 == fi1 and vi0 == vi1:
        profile = cube[fi0, vi0]
    elif fi0 == fi1:
        profile = (1.0 - vt) * cube[fi0, vi0] + vt * cube[fi0, vi1]
    elif vi0 == vi1:
        profile = (1.0 - ft) * cube[fi0, vi0] + ft * cube[fi1, vi0]
    else:
        p0 = (1.0 - vt) * cube[fi0, vi0] + vt * cube[fi0, vi1]
        p1 = (1.0 - vt) * cube[fi1, vi0] + vt * cube[fi1, vi1]
        profile = (1.0 - ft) * p0 + ft * p1
    return wave, profile


def _evaluate_species_varying_fwhm(
    w_query: np.ndarray,
    fwhm_vec: np.ndarray,
    w_lut: np.ndarray,
    slice_2d: np.ndarray,
    fwhm_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate a species transmission slice with wavelength-varying FWHM.

    Parameters
    ----------
    w_query : numpy.ndarray
        Shifted topocentric query wavelengths in Angstrom.
    fwhm_vec : numpy.ndarray
        Per-pixel LSF FWHM in Angstrom aligned with ``w_query``.
    w_lut : numpy.ndarray
        Ascending LUT wavelength grid for this species.
    slice_2d : numpy.ndarray
        Column-interpolated 2D array of shape ``(len(fwhm_grid), len(w_lut))``.
    fwhm_grid : numpy.ndarray
        Ascending LUT FWHM knots in Angstrom.

    Returns
    -------
    numpy.ndarray
        Transmission vector aligned with ``w_query`` (``1.0`` outside ``w_lut``).
    """
    if len(w_query) == 0:
        return np.ones(0, dtype=np.float64)
    fw_clamped = np.clip(fwhm_vec, float(fwhm_grid[0]), float(fwhm_grid[-1]))
    hi = np.clip(np.searchsorted(fwhm_grid, fw_clamped, side="right"), 1, len(fwhm_grid) - 1)
    lo = hi - 1
    denom = np.maximum(fwhm_grid[hi] - fwhm_grid[lo], 1e-12)
    ft = np.clip((fw_clamped - fwhm_grid[lo]) / denom, 0.0, 1.0)

    # Interpolate each required FWHM row onto w_query once, then blend per pixel.
    used_rows = np.unique(np.concatenate((lo, hi)))
    interp_rows: Dict[int, np.ndarray] = {}
    for r in used_rows:
        idx_r = int(r)
        interp_rows[idx_r] = np.interp(w_query, w_lut, slice_2d[idx_r], left=1.0, right=1.0)

    out = np.ones(len(w_query), dtype=np.float64)
    for r_lo in np.unique(lo):
        mask = lo == r_lo
        r_hi = int(r_lo) + 1
        out[mask] = (1.0 - ft[mask]) * interp_rows[int(r_lo)][mask] + ft[mask] * interp_rows[r_hi][mask]
    return out


def _continuum_coupled_ssr(u: np.ndarray, y: np.ndarray, trans: np.ndarray, deg: int) -> float:
    """Evaluate Molecfit-style simultaneous continuum-and-transmission SSR.

    Minimizes ``sum((y - P_deg(u) * trans)^2)`` analytically over the polynomial
    continuum coefficients so smooth response curvature does not bias the fit.

    Parameters
    ----------
    u : numpy.ndarray
        Normalized wavelength coordinates in ``[-1, 1]``.
    y : numpy.ndarray
        Median-normalized observed flux vector.
    trans : numpy.ndarray
        Trial telluric transmission vector on the same pixels.
    deg : int
        Continuum polynomial degree.

    Returns
    -------
    float
        Minimum sum of squared residuals.
    """
    design = np.vander(u, N=deg + 1, increasing=True) * trans[:, None]
    coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    return float(np.dot(resid, resid))


def _log_highpass(wave: np.ndarray, log_vals: np.ndarray, half_win_A: float = 16.0) -> np.ndarray:
    """Subtract a ``+/-half_win_A`` local boxcar mean in log-flux space.

    In log space, multiplicative stellar continuum and telluric transmission
    separate additively, suppressing broad M-giant ``TiO`` molecular slopes while
    preserving sharp ``H2O`` absorption troughs.

    Parameters
    ----------
    wave : numpy.ndarray
        Ascending topocentric wavelength array in Angstrom.
    log_vals : numpy.ndarray
        Natural logarithm of positive flux or transmission values.
    half_win_A : float, optional
        Half-width of the running mean window in Angstrom (default ``16.0``).

    Returns
    -------
    numpy.ndarray
        Zero-mean high-pass filtered log profile.
    """
    left = np.searchsorted(wave, wave - half_win_A, side="left")
    right = np.searchsorted(wave, wave + half_win_A, side="right")
    csum = np.concatenate(([0.0], np.cumsum(log_vals)))
    counts = np.maximum(1, right - left)
    return log_vals - (csum[right] - csum[left]) / counts


def _to_topocentric_wavelength(wave_helio: np.ndarray, vhelio_ms: float) -> np.ndarray:
    """Invert heliocentric Doppler shift back to topocentric air wavelength.

    Parameters
    ----------
    wave_helio : numpy.ndarray
        Input wavelength vector in Angstrom (heliocentric if ``vhelio_ms != 0``).
    vhelio_ms : float
        Applied heliocentric radial-velocity correction in ``m s^-1``.

    Returns
    -------
    numpy.ndarray
        Topocentric wavelength vector in Angstrom.
    """
    arr = np.asarray(wave_helio, dtype=np.float64)
    if not vhelio_ms or not math.isfinite(vhelio_ms):
        return arr
    return arr / (1.0 + float(vhelio_ms) / C_MS)


def _evaluate_transmission(
    wave_topo: np.ndarray,
    airmass: float,
    pwv_eff: float,
    fw_o2: float,
    dl_o2: float,
    fw_h2: float,
    dl_h2: float,
    lut: TelluricLUT,
    t_floor: float = 0.25,
) -> np.ndarray:
    """Synthesize continuous, step-free LUT transmission over the full optical span.

    Evaluates ``O2`` (``6245-7040 A``) and ``H2O`` (``5856-7447 A``) across the
    entire LUT coverage with no artificial window clipping, interpolating
    ``FWHM(w)`` and ``dl(w)`` smoothly between the ``O2-B`` (``6896.5 A``) and
    ``H2O-7200`` (``7237.5 A``) anchor wavelengths.

    Parameters
    ----------
    wave_topo : numpy.ndarray
        Topocentric wavelength array in Angstrom.
    airmass : float
        Mid-exposure target airmass ``sec(z)``.
    pwv_eff : float
        Effective line-of-sight water vapor ``PWV * airmass`` in mm.
    fw_o2, dl_o2 : float
        LSF FWHM and wavelength shift (Angstrom) at the ``O2-B`` anchor.
    fw_h2, dl_h2 : float
        LSF FWHM and wavelength shift (Angstrom) at the ``H2O-7200`` anchor.
    lut : TelluricLUT
        Loaded continuous site telluric lookup table.
    t_floor : float, optional
        Lower transmission clip to prevent division amplification (default ``0.25``).

    Returns
    -------
    numpy.ndarray
        Continuous transmission vector aligned with ``wave_topo`` (``1.0`` outside
        the line-list coverage).
    """
    trans = np.ones(len(wave_topo), dtype=np.float64)
    alpha = np.clip((wave_topo - ANCHOR_O2_A) / (ANCHOR_H2O_A - ANCHOR_O2_A), 0.0, 1.0)
    fw_vec = (1.0 - alpha) * float(fw_o2) + alpha * float(fw_h2)
    dl_vec = (1.0 - alpha) * float(dl_o2) + alpha * float(dl_h2)

    # Full-range continuous O2 transmission.
    w_o2_lut, slice_o2 = _interpolate_column_slice(lut, "o2", airmass)
    sel_o2 = (wave_topo >= float(w_o2_lut[0]) - 5.0) & (wave_topo <= float(w_o2_lut[-1]) + 5.0)
    if np.any(sel_o2):
        trans[sel_o2] *= _evaluate_species_varying_fwhm(
            wave_topo[sel_o2] - dl_vec[sel_o2], fw_vec[sel_o2], w_o2_lut, slice_o2, lut.fwhm_grid
        )

    # Full-range continuous H2O transmission.
    w_h2_lut, slice_h2 = _interpolate_column_slice(lut, "h2o", pwv_eff)
    sel_h2 = (wave_topo >= float(w_h2_lut[0]) - 5.0) & (wave_topo <= float(w_h2_lut[-1]) + 5.0)
    if np.any(sel_h2):
        trans[sel_h2] *= _evaluate_species_varying_fwhm(
            wave_topo[sel_h2] - dl_vec[sel_h2], fw_vec[sel_h2], w_h2_lut, slice_h2, lut.fwhm_grid
        )

    return np.clip(trans, t_floor, 1.0)


def _refine_o2_continuous(
    wo2: np.ndarray,
    uo2: np.ndarray,
    yo2: np.ndarray,
    airmass: float,
    lut: TelluricLUT,
    fw_init: float,
    dl_init: float,
    dl_limit: float,
    h2o_trans_fn=None,
) -> Tuple[float, float]:
    """Continuously refine ``(fw_o2, dl_o2)`` between LUT FWHM knots on ``O2-B``.

    Parameters
    ----------
    wo2, uo2, yo2 : numpy.ndarray
        Topocentric wavelengths, normalized coordinates, and normalized fluxes
        in the ``O2-B`` window (``6858-6935 A``).
    airmass : float
        Mid-exposure airmass.
    lut : TelluricLUT
        Loaded site telluric lookup table.
    fw_init, dl_init : float
        Initial coarse optimum ``(fw_o2, dl_o2)`` in Angstrom.
    dl_limit : float
        Maximum allowed ``|dl_o2|`` search bound in Angstrom.
    h2o_trans_fn : callable or None, optional
        Optional callable ``f(dl, fw) -> numpy.ndarray`` returning ``H2O``
        transmission on ``wo2`` to couple water lines inside the ``O2-B`` fit.

    Returns
    -------
    best_fw, best_dl : float
        Continuously refined ``O2-B`` FWHM and wavelength shift in Angstrom.
    """
    fw_min, fw_max = float(lut.fwhm_grid[0]), float(lut.fwhm_grid[-1])
    best_fw = float(np.clip(fw_init, fw_min, fw_max))
    best_dl = float(np.clip(dl_init, -dl_limit, dl_limit))
    best_err = math.inf

    for fw_span, fw_n, dl_span, dl_n in ((0.8, 17, 0.24, 13), (0.16, 9, 0.06, 9)):
        fw_lo = max(fw_min, best_fw - fw_span)
        fw_hi = min(fw_max, best_fw + fw_span)
        dl_lo = max(-dl_limit, best_dl - dl_span)
        dl_hi = min(dl_limit, best_dl + dl_span)
        fw_cands = np.array([fw_lo]) if fw_hi <= fw_lo + 1e-6 else np.linspace(fw_lo, fw_hi, fw_n)
        dl_cands = np.array([dl_lo]) if dl_hi <= dl_lo + 1e-6 else np.linspace(dl_lo, dl_hi, dl_n)
        for fw in fw_cands:
            wg, prof = _interpolate_lut_profile(lut, "o2", airmass, float(fw))
            for dl in dl_cands:
                tm = np.interp(wo2 - float(dl), wg, prof, left=1.0, right=1.0)
                if h2o_trans_fn is not None:
                    tm = tm * h2o_trans_fn(float(dl), float(fw))
                err = _continuum_coupled_ssr(uo2, yo2, tm, deg=2)
                if err < best_err:
                    best_err, best_fw, best_dl = err, float(fw), float(dl)
    return best_fw, best_dl


def _fit_h2o_joint(
    wh2: np.ndarray,
    uh2: np.ndarray,
    yh2: np.ndarray,
    dl_anchor: float,
    fw_anchor: float,
    lut: TelluricLUT,
) -> Tuple[float, float, float]:
    """Jointly fit ``(fw_h2, pwv_eff, dl_h2)`` on ``H2O-7200`` without fixed-PWV bias.

    Eliminates the ``FWHM-PWV`` degeneracy of sequential fixed-PWV fitting by
    running a full 2D joint ``(fw_h2, pwv_eff)`` grid search followed by
    alternating continuous refinement of ``dl_h2`` and ``(fw_h2, pwv_eff)``.

    Parameters
    ----------
    wh2, uh2, yh2 : numpy.ndarray
        Topocentric wavelengths, normalized coordinates, and normalized fluxes
        in the ``H2O-7200`` window (``7150-7325 A``).
    dl_anchor : float
        Initial wavelength-shift center (typically ``dl_o2``) in Angstrom.
    fw_anchor : float
        Initial FWHM estimate (typically ``fw_o2``) in Angstrom.
    lut : TelluricLUT
        Loaded site telluric lookup table.

    Returns
    -------
    best_fw, best_pwv_eff, best_dl : float
        Jointly optimized ``H2O-7200`` FWHM (Angstrom), effective ``PWV * airmass``
        (mm), and wavelength shift (Angstrom).
    """
    fw_min, fw_max = float(lut.fwhm_grid[0]), float(lut.fwhm_grid[-1])
    pwv_max = float(lut.h2o_pwv_grid[-1])

    # 1. Estimate rough shift dl_h2 across three broad PWV regimes (3, 12, 35 mm).
    dl_min = dl_anchor - 2.0
    dl_max = dl_anchor + 2.0
    best_dl = dl_anchor
    best_err = math.inf
    for pe_probe in (3.0, 12.0, min(35.0, pwv_max)):
        wg, prof = _interpolate_lut_profile(lut, "h2o", pe_probe, fw_anchor)
        for dl in np.linspace(dl_min, dl_max, 21):
            tm = np.interp(wh2 - float(dl), wg, prof, left=1.0, right=1.0)
            err = _continuum_coupled_ssr(uh2, yh2, tm, deg=2)
            if err < best_err:
                best_err, best_dl = err, float(dl)

    # 2. Full 2D joint search over continuous FWHM and geometric PWV grid.
    fw_lo_search = max(fw_min, fw_anchor - 1.5)
    fw_hi_search = min(fw_max, fw_anchor + 3.5)
    fw_coarse = np.unique(np.clip(
        np.concatenate((lut.fwhm_grid[(lut.fwhm_grid >= fw_lo_search) & (lut.fwhm_grid <= fw_hi_search)],
                        np.linspace(fw_lo_search, fw_hi_search, 9))),
        fw_min, fw_max,
    ))
    pwv_coarse = np.geomspace(0.4, max(1.0, pwv_max), 16)

    wh2_sh = wh2 - best_dl
    best_fw = float(np.clip(fw_anchor, fw_min, fw_max))
    best_pwv = 6.0
    best_err = math.inf
    for pe in pwv_coarse:
        wg, slice_2d = _interpolate_column_slice(lut, "h2o", float(pe))
        for fw in fw_coarse:
            fi0, fi1, ft = _bracket_grid_index(lut.fwhm_grid, float(fw))
            prof = slice_2d[fi0] if fi0 == fi1 else (1.0 - ft) * slice_2d[fi0] + ft * slice_2d[fi1]
            tm = np.interp(wh2_sh, wg, prof, left=1.0, right=1.0)
            err = _continuum_coupled_ssr(uh2, yh2, tm, deg=2)
            if err < best_err:
                best_err, best_fw, best_pwv = err, float(fw), float(pe)

    # 3. Two alternating continuous refinement passes over dl_h2 and (fw_h2, pwv_eff).
    for dl_span, fw_span, pwv_frac in ((0.45, 0.70, 0.28), (0.12, 0.18, 0.08)):
        wg, prof = _interpolate_lut_profile(lut, "h2o", best_pwv, best_fw)
        for dl in np.linspace(max(dl_min, best_dl - dl_span), min(dl_max, best_dl + dl_span), 13):
            tm = np.interp(wh2 - float(dl), wg, prof, left=1.0, right=1.0)
            err = _continuum_coupled_ssr(uh2, yh2, tm, deg=2)
            if err < best_err:
                best_err, best_dl = err, float(dl)

        wh2_sh = wh2 - best_dl
        fw_lo = max(fw_min, best_fw - fw_span)
        fw_hi = min(fw_max, best_fw + fw_span)
        pe_lo = max(0.2, best_pwv * (1.0 - pwv_frac))
        pe_hi = min(pwv_max, max(pe_lo + 0.1, best_pwv * (1.0 + pwv_frac)))
        fw_sub = np.array([fw_lo]) if fw_hi <= fw_lo + 1e-6 else np.linspace(fw_lo, fw_hi, 9)
        pe_sub = np.array([pe_lo]) if pe_hi <= pe_lo + 1e-6 else np.linspace(pe_lo, pe_hi, 11)
        for pe in pe_sub:
            wg, slice_2d = _interpolate_column_slice(lut, "h2o", float(pe))
            for fw in fw_sub:
                fi0, fi1, ft = _bracket_grid_index(lut.fwhm_grid, float(fw))
                prof = slice_2d[fi0] if fi0 == fi1 else (1.0 - ft) * slice_2d[fi0] + ft * slice_2d[fi1]
                tm = np.interp(wh2_sh, wg, prof, left=1.0, right=1.0)
                err = _continuum_coupled_ssr(uh2, yh2, tm, deg=2)
                if err < best_err:
                    best_err, best_fw, best_pwv = err, float(fw), float(pe)

    return best_fw, best_pwv, best_dl


def _collect_boundary_flags(
    lut: TelluricLUT,
    airmass: float,
    pwv_eff: float,
    fw_o2: float,
    fw_h2: float,
    dl_at_bound: bool = False,
    pwv_at_bound: bool = False,
    pwv_assumed: bool = False,
    pwv_prior_only: bool = False,
) -> Tuple[str, ...]:
    """Assemble provenance flags whenever fitted values hit LUT or search limits.

    Parameters
    ----------
    lut : TelluricLUT
        Loaded site telluric lookup table.
    airmass : float
        Mid-exposure airmass.
    pwv_eff : float
        Effective water vapor ``PWV * airmass`` in mm.
    fw_o2, fw_h2 : float
        Adopted ``O2-B`` and ``H2O-7200`` FWHM values in Angstrom.
    dl_at_bound : bool, optional
        Whether wavelength shift hit its search limit.
    pwv_at_bound : bool, optional
        Whether target ``PWV`` hit its prior-relative bound.
    pwv_assumed : bool, optional
        Whether ``PWV`` fell back to an assumed default because ``H2O-7200`` lacked pixels.
    pwv_prior_only : bool, optional
        Whether target ``PWV`` retained the bracketing prior because ``H2O-7200`` lacked pixels.

    Returns
    -------
    tuple of str
        Ordered unique flag tokens (empty when all parameters lie inside bounds).
    """
    flags = []
    if airmass < float(lut.o2_x_grid[0]) - 1e-6:
        flags.append("O2_GRID_LO")
    elif airmass > float(lut.o2_x_grid[-1]) + 1e-6:
        flags.append("O2_GRID_HI")
    if pwv_assumed:
        flags.append("PWV_ASSUMED")
    elif pwv_prior_only:
        flags.append("PWV_PRIOR_ONLY")
    elif pwv_eff >= float(lut.h2o_pwv_grid[-1]) - 1e-3:
        flags.append("PWV_GRID_HI")
    fw_min, fw_max = float(lut.fwhm_grid[0]), float(lut.fwhm_grid[-1])
    if min(fw_o2, fw_h2) <= fw_min + 1e-3:
        flags.append("FWHM_GRID_LO")
    if max(fw_o2, fw_h2) >= fw_max - 1e-3:
        flags.append("FWHM_GRID_HI")
    if dl_at_bound:
        flags.append("DL_BOUND")
    if pwv_at_bound:
        flags.append("PWV_BOUND")
    return tuple(flags)


def fit_standard_telluric(
    wave_helio: np.ndarray,
    flux: np.ndarray,
    valid: np.ndarray,
    airmass: float,
    lut: TelluricLUT,
    vhelio_ms: float = 0.0,
    config: Optional[Mapping] = None,
) -> TelluricResult:
    """Jointly fit telluric parameters on a bracketing early/solar-type flux standard.

    Called inside ``generate_response_file`` prior to response-spline fitting so
    the standard spectrum is cleaned across the full optical line-list span and
    its fitted atmospheric/LSF parameters serve as the time-interpolated prior
    for associated science targets.

    Parameters
    ----------
    wave_helio : numpy.ndarray
        Standard-star wavelength vector in Angstrom.
    flux : numpy.ndarray
        Standard-star flux density vector.
    valid : numpy.ndarray
        Boolean validity mask aligned with ``wave_helio``.
    airmass : float
        Mid-exposure airmass ``sec(z)`` of the standard frame.
    lut : TelluricLUT
        Loaded continuous site telluric lookup table.
    vhelio_ms : float, optional
        Applied heliocentric velocity shift in ``m s^-1`` (default ``0.0``).
    config : mapping or None, optional
        Optional KHOSTspec configuration mapping containing a ``Telluric`` block.

    Returns
    -------
    TelluricResult
        Fitted standard-star telluric parameters, flags, and continuous transmission array.
    """
    tcfg = dict((config or {}).get("Telluric") or {})
    floor_raw = tcfg.get("transmission_floor")
    t_floor = float(floor_raw) if floor_raw is not None else 0.25

    wt = _to_topocentric_wavelength(wave_helio, vhelio_ms)
    if airmass is None or not math.isfinite(float(airmass)) or float(airmass) <= 0.0:
        return TelluricResult(np.ones_like(wt), 0.0, 0.0, 0.0, 0.0, 0.0, "skipped", lut.path.name, False, (), False)
    airmass = float(airmass)
    fl = np.asarray(flux, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool) & np.isfinite(fl) & (fl > 0)

    # 1. Coarse + continuous fit of O2-B (6858-6935 A) at known header airmass.
    sel_o2 = ok & (wt >= 6858.0) & (wt <= 6935.0)
    if sel_o2.sum() < 15:
        return TelluricResult(np.ones_like(wt), 0.0, 0.0, 0.0, 0.0, 0.0, "skipped", lut.path.name, False, (), False)

    wo2 = wt[sel_o2]
    uo2 = (wo2 - 6896.5) / 38.5
    yo2 = fl[sel_o2] / max(float(np.median(fl[sel_o2])), 1e-30)

    dl_limit_o2 = 3.0
    best_fw_o2 = float(lut.fwhm_grid[len(lut.fwhm_grid) // 2])
    best_dl_o2 = 0.0
    best_err = math.inf
    for fw in lut.fwhm_grid:
        wg, prof = _interpolate_lut_profile(lut, "o2", airmass, float(fw))
        for dl in np.linspace(-dl_limit_o2, dl_limit_o2, 41):
            tm = np.interp(wo2 - float(dl), wg, prof, left=1.0, right=1.0)
            err = _continuum_coupled_ssr(uo2, yo2, tm, deg=2)
            if err < best_err:
                best_err, best_fw_o2, best_dl_o2 = err, float(fw), float(dl)

    best_fw_o2, best_dl_o2 = _refine_o2_continuous(
        wo2, uo2, yo2, airmass, lut, best_fw_o2, best_dl_o2, dl_limit_o2
    )

    # 2. Joint (fw_h2, pwv_eff, dl_h2) fit on H2O-7200 (7150-7325 A).
    sel_h2 = ok & (wt >= 7150.0) & (wt <= 7325.0)
    best_fw_h2 = best_fw_o2
    best_dl_h2 = best_dl_o2
    best_pwv_eff = 4.0 * airmass
    pwv_fitted = False

    if sel_h2.sum() >= 20:
        pwv_fitted = True
        wh2 = wt[sel_h2]
        uh2 = (wh2 - 7237.5) / 87.5
        yh2 = fl[sel_h2] / max(float(np.median(fl[sel_h2])), 1e-30)
        best_fw_h2, best_pwv_eff, best_dl_h2 = _fit_h2o_joint(
            wh2, uh2, yh2, best_dl_o2, best_fw_o2, lut
        )

        # 3. Re-refine O2-B including the fitted H2O lines inside 6858-6935 A.
        w_h2_lut, slice_h2 = _interpolate_column_slice(lut, "h2o", best_pwv_eff)

        def _h2o_in_o2(dl_val: float, fw_val: float) -> np.ndarray:
            """Interpolate H2O transmission inside O2-B for coupled refinement."""
            fi0, fi1, ft = _bracket_grid_index(lut.fwhm_grid, fw_val)
            prof_h2 = slice_h2[fi0] if fi0 == fi1 else (1.0 - ft) * slice_h2[fi0] + ft * slice_h2[fi1]
            return np.interp(wo2 - dl_val, w_h2_lut, prof_h2, left=1.0, right=1.0)

        old_fw_o2, old_dl_o2 = best_fw_o2, best_dl_o2
        best_fw_o2, best_dl_o2 = _refine_o2_continuous(
            wo2, uo2, yo2, airmass, lut, best_fw_o2, best_dl_o2, dl_limit_o2,
            h2o_trans_fn=_h2o_in_o2,
        )
        if abs(best_fw_o2 - old_fw_o2) > 0.2 or abs(best_dl_o2 - old_dl_o2) > 0.1:
            best_fw_h2, best_pwv_eff, best_dl_h2 = _fit_h2o_joint(
                wh2, uh2, yh2, best_dl_o2, best_fw_o2, lut
            )

    flags = _collect_boundary_flags(
        lut,
        airmass,
        best_pwv_eff,
        best_fw_o2,
        best_fw_h2,
        dl_at_bound=(abs(best_dl_o2) >= dl_limit_o2 - 1e-3),
        pwv_at_bound=False,
        pwv_assumed=(not pwv_fitted),
    )

    trans = _evaluate_transmission(
        wt, airmass, best_pwv_eff, best_fw_o2, best_dl_o2, best_fw_h2, best_dl_h2,
        lut, t_floor=t_floor,
    )
    return TelluricResult(
        transmission=trans,
        pwv_zenith_mm=best_pwv_eff / max(airmass, 1.0),
        fw_o2=best_fw_o2,
        dl_o2=best_dl_o2,
        fw_h2=best_fw_h2,
        dl_h2=best_dl_h2,
        mode="standard_fit",
        lut_name=lut.path.name,
        applied=True,
        flags=flags,
        pwv_fitted=pwv_fitted,
    )


def fit_target_telluric(
    wave_helio: np.ndarray,
    flux: np.ndarray,
    valid: np.ndarray,
    airmass: float,
    lut: TelluricLUT,
    prior: Optional[Mapping[str, float]],
    vhelio_ms: float = 0.0,
    config: Optional[Mapping] = None,
) -> TelluricResult:
    """Fit target telluric transmission via the prior-anchored hybrid algorithm.

    Transfers instrumental LSF widths ``(fw_o2, fw_h2)`` and baseline atmospheric
    ``PWV`` from the time-interpolated bracketing standards, refines target
    flexure ``dl_o2`` on the ``O2-B`` core (``6862-6922 A``, including nominal
    ``H2O`` lines), and tracks intra-night ``PWV`` drift within
    ``+/-pwv_prior_rel_bound`` using a TiO-immune ``+/-16 A`` log high-pass
    filter on ``7166-7325 A``. Safe across O-type through M-giant/symbiotic
    spectra such as T CrB.

    Parameters
    ----------
    wave_helio : numpy.ndarray
        Science-target wavelength vector in Angstrom.
    flux : numpy.ndarray
        Science-target flux density vector.
    valid : numpy.ndarray
        Boolean validity mask aligned with ``wave_helio``.
    airmass : float
        Mid-exposure airmass ``sec(z)`` of the science frame.
    lut : TelluricLUT
        Loaded continuous site telluric lookup table.
    prior : mapping or None
        Time-interpolated bracketing-standard prior with keys ``"pwv"``,
        ``"fw_o2"``, ``"dl_o2"``, ``"fw_h2"``, and ``"dl_h2"`` from
        :func:`interpolate_prior`. If ``None`` or incomplete, correction is
        safely skipped.
    vhelio_ms : float, optional
        Applied heliocentric velocity shift in ``m s^-1`` (default ``0.0``).
    config : mapping or None, optional
        Optional KHOSTspec configuration mapping containing a ``Telluric`` block.

    Returns
    -------
    TelluricResult
        Hybrid-fitted telluric parameters, flags, and continuous transmission array.
    """
    tcfg = dict((config or {}).get("Telluric") or {})
    floor_raw = tcfg.get("transmission_floor")
    t_floor = float(floor_raw) if floor_raw is not None else 0.25
    pwv_bound_raw = tcfg.get("pwv_prior_rel_bound")
    pwv_rel_bound = float(pwv_bound_raw) if pwv_bound_raw is not None else 0.35
    dl_bound_raw = tcfg.get("dl_prior_bound_A")
    dl_prior_bound = float(dl_bound_raw) if dl_bound_raw is not None else 1.00

    wt = _to_topocentric_wavelength(wave_helio, vhelio_ms)
    req_keys = ("pwv", "fw_o2", "fw_h2", "dl_o2", "dl_h2")
    if (
        airmass is None
        or not math.isfinite(float(airmass))
        or float(airmass) <= 0.0
        or prior is None
        or not all(k in prior and math.isfinite(float(prior[k])) for k in req_keys)
    ):
        return TelluricResult(np.ones_like(wt), 0.0, 0.0, 0.0, 0.0, 0.0, "skipped", lut.path.name, False, (), False)
    airmass = float(airmass)

    p_pwv = float(prior["pwv"])
    fw_o2 = float(prior["fw_o2"])
    fw_h2 = float(prior["fw_h2"])
    p_dl_o2 = float(prior["dl_o2"])
    p_dl_h2 = float(prior["dl_h2"])

    fl = np.asarray(flux, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool) & np.isfinite(fl) & (fl > 0)

    pwv_nom_eff = p_pwv * airmass
    best_dl_o2 = p_dl_o2
    dl_at_bound = False

    # 1. Refine flexure shift dl_o2 within +/-dl_prior_bound on the O2-B core (with nominal H2O).
    sel_o2 = ok & (wt >= 6862.0) & (wt <= 6922.0)
    if sel_o2.sum() >= 12:
        wo2 = wt[sel_o2]
        uo2 = (wo2 - 6892.0) / 30.0
        yo2 = fl[sel_o2] / max(float(np.median(fl[sel_o2])), 1e-30)
        wg_o2, prof_o2 = _interpolate_lut_profile(lut, "o2", airmass, fw_o2)
        wg_h2_o2, prof_h2_o2 = _interpolate_lut_profile(lut, "h2o", pwv_nom_eff, fw_o2)
        dl_cands = np.array([p_dl_o2]) if dl_prior_bound <= 1e-6 else (
            p_dl_o2 + np.linspace(-dl_prior_bound, dl_prior_bound, 31)
        )
        best_err = math.inf
        for dl in dl_cands:
            wq = wo2 - float(dl)
            tm = np.interp(wq, wg_o2, prof_o2, left=1.0, right=1.0)
            tm = tm * np.interp(wq, wg_h2_o2, prof_h2_o2, left=1.0, right=1.0)
            # Degree-3 continuum absorbs M-giant TiO 6852 A band wings cleanly.
            err = _continuum_coupled_ssr(uo2, yo2, tm, deg=3)
            if err < best_err:
                best_err, best_dl_o2 = err, float(dl)
        if dl_prior_bound > 1e-6 and abs(best_dl_o2 - p_dl_o2) >= dl_prior_bound - 1e-3:
            dl_at_bound = True

    # 2. Track intra-night PWV drift on 7166-7325 A (excluding TiO 7126/7159 A cliffs).
    best_dl_h2 = p_dl_h2 + (best_dl_o2 - p_dl_o2)
    best_pwv_eff = pwv_nom_eff
    pwv_at_bound = False
    pwv_fitted = False

    sel_h2 = ok & (wt >= 7166.0) & (wt <= 7325.0)
    if sel_h2.sum() >= 20:
        pwv_fitted = True
        wh2 = wt[sel_h2]
        hp_obs = _log_highpass(wh2, np.log(np.maximum(fl[sel_h2], 1e-30)), half_win_A=16.0)

        wg, prof_nom = _interpolate_lut_profile(lut, "h2o", max(0.5, pwv_nom_eff), fw_h2)
        best_eh = math.inf
        dl_center = best_dl_h2
        dl_diff_bound = min(0.6, dl_prior_bound)
        dl_h2_cands = np.array([dl_center]) if dl_diff_bound <= 1e-6 else (
            dl_center + np.linspace(-dl_diff_bound, dl_diff_bound, 17)
        )
        for dl in dl_h2_cands:
            tm = np.interp(wh2 - float(dl), wg, prof_nom, left=1.0, right=1.0)
            hp_mod = _log_highpass(wh2, np.log(np.maximum(tm, 0.1)), half_win_A=16.0)
            s_yy = max(float(np.dot(hp_mod, hp_mod)), 1e-12)
            scale = max(0.0, float(np.dot(hp_obs, hp_mod)) / s_yy)
            diff = hp_obs - scale * hp_mod
            err = float(np.dot(diff, diff))
            if err < best_eh:
                best_eh, best_dl_h2 = err, float(dl)

        wh2_sh = wh2 - best_dl_h2
        pwv_max = float(lut.h2o_pwv_grid[-1])
        pe_lo = float(np.clip(pwv_nom_eff * (1.0 - pwv_rel_bound), 0.2, pwv_max))
        pe_hi = float(np.clip(pwv_nom_eff * (1.0 + pwv_rel_bound), pe_lo, pwv_max))
        pwv_cands = np.array([pe_lo]) if pe_hi <= pe_lo + 1e-6 else np.linspace(pe_lo, pe_hi, 15)
        best_ep = math.inf
        for pe in pwv_cands:
            wg, prof = _interpolate_lut_profile(lut, "h2o", float(pe), fw_h2)
            tm = np.interp(wh2_sh, wg, prof, left=1.0, right=1.0)
            hp_mod = _log_highpass(wh2, np.log(np.maximum(tm, 0.1)), half_win_A=16.0)
            diff = hp_obs - hp_mod
            err = float(np.dot(diff, diff))
            if err < best_ep:
                best_ep, best_pwv_eff = err, float(pe)
        # Second-pass local refinement removes coarse 5% grid discretization error.
        if len(pwv_cands) > 1:
            step = float(pwv_cands[1] - pwv_cands[0])
            fine_lo = max(pe_lo, best_pwv_eff - step)
            fine_hi = min(pe_hi, best_pwv_eff + step)
            if fine_hi > fine_lo + 1e-6:
                for pe in np.linspace(fine_lo, fine_hi, 9):
                    wg, prof = _interpolate_lut_profile(lut, "h2o", float(pe), fw_h2)
                    tm = np.interp(wh2_sh, wg, prof, left=1.0, right=1.0)
                    hp_mod = _log_highpass(wh2, np.log(np.maximum(tm, 0.1)), half_win_A=16.0)
                    diff = hp_obs - hp_mod
                    err = float(np.dot(diff, diff))
                    if err < best_ep:
                        best_ep, best_pwv_eff = err, float(pe)
        if pwv_rel_bound > 1e-6 and pe_hi > pe_lo + 1e-3:
            if best_pwv_eff <= pe_lo + 1e-3 or best_pwv_eff >= pe_hi - 1e-3:
                pwv_at_bound = True

    flags = _collect_boundary_flags(
        lut,
        airmass,
        best_pwv_eff,
        fw_o2,
        fw_h2,
        dl_at_bound=dl_at_bound,
        pwv_at_bound=pwv_at_bound,
        pwv_assumed=False,
        pwv_prior_only=(not pwv_fitted),
    )

    trans = _evaluate_transmission(
        wt, airmass, best_pwv_eff, fw_o2, best_dl_o2, fw_h2, best_dl_h2,
        lut, t_floor=t_floor,
    )
    return TelluricResult(
        transmission=trans,
        pwv_zenith_mm=best_pwv_eff / max(airmass, 1.0),
        fw_o2=fw_o2,
        dl_o2=best_dl_o2,
        fw_h2=fw_h2,
        dl_h2=best_dl_h2,
        mode="target_fit",
        lut_name=lut.path.name,
        applied=True,
        flags=flags,
        pwv_fitted=pwv_fitted,
    )


# =============================================================================
# 3. KHOSTspec Pipeline Integration Helpers
# =============================================================================

def apply_telluric_correction(observed, native, result: TelluricResult):
    """Divide an ``ArraySpectrum``, native source, and A+C MC draws by ``T_tel``.

    Operates strictly on in-memory arrays inside ``generate_response_file``
    without modifying ``.ec_dc.fits`` products on disk, preserving exact
    correlated Monte Carlo uncertainty propagation.

    Parameters
    ----------
    observed : ArraySpectrum
        Standard-star spectrum loaded from ``.ec_dc.fits``.
    native : tuple
        Seven-element tuple returned by ``_native_source(sci_dc_path, observed)``.
    result : TelluricResult
        Result produced by :func:`fit_standard_telluric`.

    Returns
    -------
    observed : ArraySpectrum
        Telluric-corrected in-memory spectrum.
    native : tuple
        Corresponding telluric-corrected native-source tuple.
    """
    if not result.applied:
        return observed, native
    t_obs = np.asarray(result.transmission, dtype=np.float64)
    observed.flux = observed.flux / t_obs
    observed.variance = observed.variance / (t_obs * t_obs)
    if observed.metadata.get("extraction_samples") is not None:
        observed.metadata["extraction_samples"] = observed.metadata["extraction_samples"] / t_obs[None, :]

    n_wave, n_flux, n_var, n_valid, n_op, n_sup, n_avail = native
    if n_avail:
        t_nat = np.interp(n_wave, observed.wave, t_obs, left=1.0, right=1.0)
        n_flux = n_flux / t_nat
        n_var = n_var / (t_nat * t_nat)
        if observed.metadata.get("native_samples") is not None:
            observed.metadata["native_samples"] = observed.metadata["native_samples"] / t_nat[None, :]
        native = (n_wave, n_flux, n_var, n_valid, n_op, n_sup, n_avail)
    else:
        native = (observed.wave, observed.flux, observed.variance, observed.valid, n_op, n_sup, n_avail)
    return observed, native


def extract_header_jd(header: Mapping) -> Optional[float]:
    """Extract observation Julian Date from standard FITS time keywords.

    Checks ``JD``, ``JD-OBS``, ``MJD`` (plus ``2400000.5``), and ``MJD-OBS``
    (plus ``2400000.5``) in priority order, matching KHOSTspec grouping order.

    Parameters
    ----------
    header : mapping
        FITS header mapping.

    Returns
    -------
    float or None
        Julian Date as float, or ``None`` if no valid numeric keyword exists.
    """
    if header is None:
        return None
    for key, offset in (("JD", 0.0), ("JD-OBS", 0.0), ("MJD", 2400000.5), ("MJD-OBS", 2400000.5)):
        val = header.get(key)
        if val is not None:
            try:
                jd = float(val) + offset
                if math.isfinite(jd):
                    return jd
            except (TypeError, ValueError):
                continue
    return None


def combine_group_prior(loaded_responses: Sequence[Tuple]) -> Optional[Dict[str, float]]:
    """Aggregate median telluric parameters and observation JD from a group.

    Called inside ``_group_response`` to package standard-star telluric metadata
    for time-interpolated downstream target correction.

    Parameters
    ----------
    loaded_responses : sequence of tuple
        Sequence of ``(ArraySpectrum, samples, identifiers)`` tuples loaded from
        the reference group's ``.res.fits`` files.

    Returns
    -------
    dict or None
        Median prior dictionary with keys ``"pwv"``, ``"fw_o2"``, ``"dl_o2"``,
        ``"fw_h2"``, ``"dl_h2"``, and optional ``"jd"``, or ``None`` if telluric
        keywords are absent.
    """
    key_map = (
        ("pwv", "TELPWV"),
        ("fw_o2", "TELFWO2"),
        ("dl_o2", "TELDLO2"),
        ("fw_h2", "TELFWH2"),
        ("dl_h2", "TELDLH2"),
    )
    collected: Dict[str, list] = {k: [] for k, _ in key_map}
    jds = []
    for spec, _, _ in loaded_responses:
        if not bool(spec.header.get("TELCORR", False)):
            continue
        # Skip standards whose H2O-7200 window was unfitted (assumed fallback PWV).
        flag_tokens = {tok.strip() for tok in str(spec.header.get("TELFLAG", "")).split(",") if tok.strip()}
        if "PWV_ASSUMED" in flag_tokens:
            continue
        for key, hdr_key in key_map:
            if hdr_key in spec.header and math.isfinite(float(spec.header[hdr_key])):
                collected[key].append(float(spec.header[hdr_key]))
        jd_val = extract_header_jd(spec.header)
        if jd_val is not None:
            jds.append(jd_val)
    if not all(collected[k] for k, _ in key_map):
        return None
    prior: Dict[str, float] = {k: float(np.median(collected[k])) for k, _ in key_map}
    if jds:
        prior["jd"] = float(np.median(jds))
    return prior


def interpolate_prior(
    front_group: Mapping,
    back_group: Mapping,
    weight: float,
    target_jd: Optional[float] = None,
) -> Optional[Dict[str, float]]:
    """Linearly interpolate bracketing front and back reference-group priors.

    Uses observation-time (``JD``) interpolation whenever ``target_jd`` and both
    bracketing group ``jd`` timestamps are finite and distinct, because zenith
    ``PWV``, spectrograph flexure, and focus vary with time rather than airmass.
    Falls back to clamped ``weight`` only when timestamps are unavailable.

    Parameters
    ----------
    front_group, back_group : mapping
        Group dictionaries returned by ``_group_response``.
    weight : float
        Fallback interpolation weight in ``[0, 1]`` when timestamps are absent.
    target_jd : float or None, optional
        Observation Julian Date of the science exposure.

    Returns
    -------
    dict or None
        Interpolated prior mapping for :func:`fit_target_telluric`, or ``None``
        when neither bracketing group carries telluric metadata.
    """
    p_front = front_group.get("telluric_prior")
    p_back = back_group.get("telluric_prior")
    param_keys = ("pwv", "fw_o2", "dl_o2", "fw_h2", "dl_h2")
    if p_front is None and p_back is None:
        return None
    if p_front is None:
        return {k: float(p_back[k]) for k in param_keys if k in p_back}
    if p_back is None:
        return {k: float(p_front[k]) for k in param_keys if k in p_front}

    jd_front = p_front.get("jd")
    jd_back = p_back.get("jd")
    if (
        target_jd is not None
        and jd_front is not None
        and jd_back is not None
        and math.isfinite(float(target_jd))
        and math.isfinite(float(jd_front))
        and math.isfinite(float(jd_back))
        and abs(float(jd_back) - float(jd_front)) > 1e-6
    ):
        w = float(np.clip((float(target_jd) - float(jd_front)) / (float(jd_back) - float(jd_front)), 0.0, 1.0))
    else:
        w = float(np.clip(weight, 0.0, 1.0))
    return {k: (1.0 - w) * float(p_front[k]) + w * float(p_back[k]) for k in param_keys if k in p_front and k in p_back}


def write_telluric_header(header, result: TelluricResult) -> None:
    """Record telluric correction provenance keywords in a FITS header.

    Every card is sized strictly within the 80-byte FITS standard to avoid
    ``VerifyWarning`` truncation notices.

    Parameters
    ----------
    header : astropy.io.fits.Header
        Mutable FITS header of a ``.res.fits`` or ``_relflux_*.fits`` product.
    result : TelluricResult
        Telluric fit result returned by :func:`fit_standard_telluric` or
        :func:`fit_target_telluric`.
    """
    if result.pwv_fitted:
        pwv_comment = "Retrieved zenith PWV (mm)"
    elif "PWV_PRIOR_ONLY" in result.flags:
        pwv_comment = "Prior zenith PWV (mm), not fitted"
    else:
        pwv_comment = "Assumed zenith PWV (mm), not fitted"
    flag_str = ",".join(result.flags)[:44] if result.flags else "NONE"
    header["TELCORR"] = (bool(result.applied), "HITRAN2020 LUT telluric correction")
    header["TELPWV"] = (round(float(result.pwv_zenith_mm), 3), pwv_comment)
    header["TELFWO2"] = (round(float(result.fw_o2), 3), "Adopted O2-B LSF FWHM (A)")
    header["TELDLO2"] = (round(float(result.dl_o2), 4), "Adopted O2-B shift (A)")
    header["TELFWH2"] = (round(float(result.fw_h2), 3), "Adopted H2O-7200 LSF FWHM (A)")
    header["TELDLH2"] = (round(float(result.dl_h2), 4), "Adopted H2O-7200 shift (A)")
    header["TELFLAG"] = (flag_str, "Telluric flags")
    header["TELLUT"] = (result.lut_name[:46], "Telluric LUT file")
