"""Site-aware HITRAN2020 telluric LUT and 3C+3B hybrid correction for KHOSTspec.

This module implements the streamlined 3C+3B hybrid telluric workflow validated
on KHAO optical spectra (O9V-G0V standards and M3 III symbiotic T CrB):

1. Automatically builds and caches an observatory- and instrument-specific
   telluric transmission lookup table (``.npz``) from the bundled compact
   HITRAN2020 line list (``hitran_telluric_lines.csv.gz``) using the site
   ``elevation`` and FWHM grid from ``config.yaml``.
2. Fits clean atmospheric and LSF parameters ``(PWV, FWHM, dl)`` on each
   bracketing flux standard star before response-spline generation
   (:func:`fit_standard_telluric`).
3. Transfers the interpolated standard-star prior to each science target and
   refines wavelength flexure on the ``O2-B`` core plus bounded ``PWV`` drift
   via a TiO-immune log high-pass filter on ``7166-7325 A``
   (:func:`fit_target_telluric`).
4. Divides flux, marginal variance, and correlated A+C Monte Carlo draws by the
   deterministic transmission curve so uncertainty covariance is preserved.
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

INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
LN2 = math.log(2.0)
SQRT_LN2 = math.sqrt(LN2)
INV_PI = 1.0 / math.pi

# Default LUT parameter grids covering KHAO red-edge field curvature and focus drift.
DEFAULT_O2_X_GRID = (0.5, 0.8, 1.0, 1.25, 1.55, 1.9, 2.3, 2.8)
DEFAULT_H2O_PWV_GRID = (0.0, 1.0, 2.5, 5.0, 8.5, 13.0, 19.0, 27.0, 38.0, 52.0)
DEFAULT_FWHM_GRID = (2.0, 3.0, 4.0, 5.0, 6.2, 7.5, 9.0)
DEFAULT_APPLY_BANDS = ("O2-gamma", "H2O-6500", "O2-B", "H2O-7200")

# Optical telluric windows inside 5865-7435 A:
#   band -> (nu_lo, nu_hi, dnu_cm1, has_o2, has_h2o, apply_lo_A, apply_hi_A)
TELLURIC_BANDS: Dict[str, Tuple[float, float, float, bool, bool, float, float]] = {
    "O2-gamma": (15760.0, 16030.0, 0.008, True,  True, 6268.0, 6332.0),
    "H2O-6500": (15220.0, 15520.0, 0.015, False, True, 6465.0, 6532.0),
    "O2-B":     (14330.0, 14620.0, 0.008, True,  True, 6855.0, 6948.0),
    "H2O-7200": (13550.0, 14090.0, 0.015, False, True, 7115.0, 7345.0),
}

_LUT_MEM_CACHE: Dict[str, "TelluricLUT"] = {}


@dataclass(frozen=True)
class TelluricLUT:
    """Pre-computed site- and instrument-specific telluric transmission table.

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
        Sorted airmass grid for ``O2`` transmission cubes.
    h2o_pwv_grid : numpy.ndarray
        Sorted effective water-vapor grid ``PWV * airmass`` in mm.
    fwhm_grid : numpy.ndarray
        Sorted instrumental LSF FWHM grid in Angstrom.
    bands : dict
        Mapping from band name to ``{"w", "o2", "h2o"}`` arrays.
    """

    path: Path
    elevation_m: float
    pressure_hpa: float
    temperature_c: float
    o2_x_grid: np.ndarray
    h2o_pwv_grid: np.ndarray
    fwhm_grid: np.ndarray
    bands: Dict[str, Dict[str, Optional[np.ndarray]]]


@dataclass(frozen=True)
class TelluricResult:
    """Telluric fit summary and transmission vector for one spectrum.

    Attributes
    ----------
    transmission : numpy.ndarray
        Deterministic atmospheric transmission on the input wavelength grid.
    pwv_zenith_mm : float
        Retrieved zenith precipitable water vapor in mm.
    fw_o2 : float
        Adopted ``O2-B`` LSF FWHM in Angstrom.
    dl_o2 : float
        Adopted topocentric wavelength shift at ``O2-B`` in Angstrom.
    fw_h2 : float
        Adopted ``H2O-7200`` LSF FWHM in Angstrom.
    dl_h2 : float
        Adopted topocentric wavelength shift at ``H2O-7200`` in Angstrom.
    mode : str
        Provenance label (``"standard_fit"``, ``"hybrid_3c3b"``, or ``"skipped"``).
    lut_name : str
        Basename of the LUT file used to synthesize ``transmission``.
    applied : bool
        ``True`` when telluric division should be applied; ``False`` if skipped.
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


# =============================================================================
# 1. HITRAN2020 Line Loading and Site-Specific LUT Generation / Caching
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
    """Construct multi-layer ``O2`` and ``H2O`` pressure-temperature profiles.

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
        Five pressure-weighted ``(weight, p_atm, temp_k)`` tuples for ``O2``.
    h2o_layers : list of tuple
        Four lower-troposphere ``(weight, p_atm, temp_k)`` tuples for ``H2O``.
    """
    if pressure_hpa is not None and math.isfinite(pressure_hpa) and pressure_hpa > 100.0:
        p0_atm = float(pressure_hpa) / 1013.25
    else:
        p0_atm = math.exp(-float(elevation_m) / SCALE_HEIGHT_M)
    t0_k = 273.15 + float(temperature_c)

    # Well-mixed O2 (scale height ~8.4 km) across 5 pressure-weighted layers.
    o2_fracs = ((0.28, 0.89), (0.26, 0.66), (0.22, 0.44), (0.15, 0.25), (0.09, 0.10))
    o2_layers = [
        (wf, p0_atm * pf, max(217.0, t0_k - 6.5 * (-8.435 * math.log(pf))))
        for wf, pf in o2_fracs
    ]
    # Tropospheric H2O (scale height ~2.2 km) concentrated near the observatory.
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
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize alias-free multi-layer Pseudo-Voigt optical depth ``tau(w_air)``.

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

    sub = lines[(lines[:, 2] >= nu_lo - 2.5) & (lines[:, 2] <= nu_hi + 2.5)]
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
        gd_arr = dop_const * nc_arr * sqrt_t
        amp_arr = amp[keep]

        # Thompson et al. (1987) unit-integral Pseudo-Voigt approximation.
        fg = 2.0 * gd_arr
        fl = 2.0 * gl_arr
        fv = (
            fg**5 + 2.69269 * (fg**4) * fl + 2.42843 * (fg**3) * (fl**2)
            + 4.47163 * (fg**2) * (fl**3) + 0.07842 * fg * (fl**4) + fl**5
        ) ** 0.2
        r = fl / fv
        eta = 1.36603 * r - 0.47719 * (r * r) + 0.11116 * (r * r * r)
        gv = 0.5 * fv

        ag_arr = (1.0 - eta) * SQRT_LN2 * INV_SQRT_PI / gv
        cg_arr = LN2 / (gv * gv)
        al_arr = eta * INV_PI * gv
        gv2_arr = gv * gv
        wing_arr = np.minimum(3.0, np.maximum(20.0 * gv, 1.0))

        j0_arr = np.maximum(0, np.floor((nc_arr - wing_arr - nu_lo) / dnu).astype(np.int64))
        j1_arr = np.minimum(npts - 1, np.ceil((nc_arr + wing_arr - nu_lo) / dnu).astype(np.int64))
        for k in range(len(nc_arr)):
            j0, j1 = int(j0_arr[k]), int(j1_arr[k])
            if j1 < j0:
                continue
            dx = nu_grid[j0:j1 + 1] - nc_arr[k]
            dx2 = dx * dx
            arg = cg_arr[k] * dx2
            gauss = np.where(arg < 25.0, ag_arr[k] * np.exp(-np.minimum(arg, 25.0)), 0.0)
            tau[j0:j1 + 1] += amp_arr[k] * (al_arr[k] / (dx2 + gv2_arr[k]) + gauss)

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
    """Synthesize and atomically write a site-specific compressed ``.npz`` LUT.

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
        Airmass knots for ``O2`` transmission cubes.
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

    payload: Dict[str, np.ndarray] = {
        "elevation_m": np.array(float(elevation_m), dtype=np.float64),
        "pressure_hpa": np.array(float(p_eff_hpa), dtype=np.float64),
        "temperature_c": np.array(float(temperature_c), dtype=np.float64),
        "fwhm_grid": fw_arr,
        "o2_x_grid": x_arr,
        "h2o_pwv_grid": p_arr,
    }

    for bname, (nu_lo, nu_hi, dnu, do_o2, do_h2o, _, _) in TELLURIC_BANDS.items():
        w_air = None
        tau_o2 = None
        tau_h2o = None
        if do_o2:
            w_air, tau_o2 = _compute_optical_depth(
                o2_lines, o2_layers, n_o2_zen, nu_lo, nu_hi, dnu, mass_amu=31.99, q_exp=1.0
            )
        if do_h2o:
            w_air2, tau_h2o = _compute_optical_depth(
                h2o_lines, h2o_layers, N_H2O_PER_MM, nu_lo, nu_hi, dnu, mass_amu=18.015, q_exp=1.5
            )
            if w_air is None:
                w_air = w_air2

        # Uniform 0.35 A topocentric lookup grid safely inside the high-res bounds.
        w0 = math.ceil(float(w_air[0]) + 4.5)
        w1 = math.floor(float(w_air[-1]) - 4.5)
        w_out = np.round(np.arange(w0, w1 + 1e-6, 0.35), 2).astype(np.float64)
        payload[f"{bname}__w"] = w_out

        if tau_o2 is not None:
            cube_o2 = np.empty((len(fw_arr), len(x_arr), len(w_out)), dtype=np.float32)
            for ix, x_am in enumerate(x_arr):
                cube_o2[:, ix, :] = _convolve_to_lut_grid(w_air, np.exp(-float(x_am) * tau_o2), w_out, fw_arr)
            payload[f"{bname}__o2"] = cube_o2

        if tau_h2o is not None:
            cube_h2 = np.empty((len(fw_arr), len(p_arr), len(w_out)), dtype=np.float32)
            for ip, pwv_eff in enumerate(p_arr):
                cube_h2[:, ip, :] = _convolve_to_lut_grid(w_air, np.exp(-float(pwv_eff) * tau_h2o), w_out, fw_arr)
            payload[f"{bname}__h2o"] = cube_h2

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
    lut_path = cache_dir / f"telluric_lut_{p_tag}_T{int(round(temp_c))}C_{fw_tag}.npz"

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
    """Load a ``.npz`` telluric LUT with per-process in-memory caching.

    Parameters
    ----------
    lut_path : pathlib.Path
        Path to a LUT created by :func:`build_telluric_lut`.

    Returns
    -------
    TelluricLUT
        Loaded immutable LUT dataclass cached for subsequent calls in this process.
    """
    resolved = str(Path(lut_path).resolve())
    cached = _LUT_MEM_CACHE.get(resolved)
    if cached is not None:
        return cached
    with np.load(resolved) as archive:
        bands: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
        for bname in TELLURIC_BANDS:
            w_key = f"{bname}__w"
            if w_key not in archive:
                continue
            bands[bname] = {
                "w": np.asarray(archive[w_key], dtype=np.float64),
                "o2": np.asarray(archive[f"{bname}__o2"], dtype=np.float64) if f"{bname}__o2" in archive else None,
                "h2o": np.asarray(archive[f"{bname}__h2o"], dtype=np.float64) if f"{bname}__h2o" in archive else None,
            }
        lut = TelluricLUT(
            path=Path(resolved),
            elevation_m=float(archive["elevation_m"]),
            pressure_hpa=float(archive["pressure_hpa"]),
            temperature_c=float(archive["temperature_c"]),
            o2_x_grid=np.asarray(archive["o2_x_grid"], dtype=np.float64),
            h2o_pwv_grid=np.asarray(archive["h2o_pwv_grid"], dtype=np.float64),
            fwhm_grid=np.asarray(archive["fwhm_grid"], dtype=np.float64),
            bands=bands,
        )
    _LUT_MEM_CACHE[resolved] = lut
    return lut


# =============================================================================
# 2. LUT Interpolation and 3C+3B Hybrid Telluric Fitting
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


def _interpolate_lut_profile(
    lut: TelluricLUT,
    band: str,
    species: str,
    column_val: float,
    fwhm: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinearly interpolate a 1D transmission profile in ``(fwhm, column_val)``.

    Parameters
    ----------
    lut : TelluricLUT
        Loaded telluric lookup table.
    band : str
        Band key in :data:`TELLURIC_BANDS`.
    species : {"o2", "h2o"}
        Absorbing species key inside the band entry.
    column_val : float
        Airmass (for ``"o2"``) or effective ``PWV * airmass`` in mm (for ``"h2o"``).
    fwhm : float
        Instrumental LSF FWHM in Angstrom.

    Returns
    -------
    wave : numpy.ndarray
        LUT topocentric wavelength grid in Angstrom.
    profile : numpy.ndarray
        Interpolated transmission profile on ``wave``.
    """
    entry = lut.bands[band]
    cube = entry[species]
    assert cube is not None
    axis = lut.o2_x_grid if species == "o2" else lut.h2o_pwv_grid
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
    return entry["w"], profile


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
    apply_bands: Sequence[str] = DEFAULT_APPLY_BANDS,
    t_floor: float = 0.25,
) -> np.ndarray:
    """Synthesize deterministic LUT transmission across all enabled bands.

    Parameters
    ----------
    wave_topo : numpy.ndarray
        Topocentric wavelength array in Angstrom.
    airmass : float
        Mid-exposure target airmass ``sec(z)``.
    pwv_eff : float
        Effective line-of-sight water vapor ``PWV * airmass`` in mm.
    fw_o2, dl_o2 : float
        LSF FWHM and wavelength shift (Angstrom) for ``O2-gamma``, ``H2O-6500``,
        and ``O2-B``.
    fw_h2, dl_h2 : float
        LSF FWHM and wavelength shift (Angstrom) for ``H2O-7200``.
    lut : TelluricLUT
        Loaded site telluric lookup table.
    apply_bands : sequence of str, optional
        Band names to include in the transmission product.
    t_floor : float, optional
        Lower transmission clip to prevent division amplification (default ``0.25``).

    Returns
    -------
    numpy.ndarray
        Transmission vector of the same shape as ``wave_topo`` (``1.0`` outside
        enabled telluric bands).
    """
    trans = np.ones(len(wave_topo), dtype=np.float64)
    for bname in apply_bands:
        if bname not in lut.bands:
            continue
        _, _, _, has_o2, has_h2o, lo_a, hi_a = TELLURIC_BANDS[bname]
        sel = (wave_topo >= lo_a) & (wave_topo <= hi_a)
        if not np.any(sel):
            continue
        fw = fw_h2 if bname == "H2O-7200" else fw_o2
        dl = dl_h2 if bname == "H2O-7200" else dl_o2
        wq = wave_topo[sel] - dl
        tb = np.ones(len(wq), dtype=np.float64)
        if has_o2 and lut.bands[bname]["o2"] is not None:
            wg, prof = _interpolate_lut_profile(lut, bname, "o2", airmass, fw)
            tb *= np.interp(wq, wg, prof, left=1.0, right=1.0)
        if has_h2o and lut.bands[bname]["h2o"] is not None:
            wg, prof = _interpolate_lut_profile(lut, bname, "h2o", pwv_eff, fw)
            tb *= np.interp(wq, wg, prof, left=1.0, right=1.0)
        trans[sel] *= np.clip(tb, t_floor, 1.0)
    return trans


def fit_standard_telluric(
    wave_helio: np.ndarray,
    flux: np.ndarray,
    valid: np.ndarray,
    airmass: float,
    lut: TelluricLUT,
    vhelio_ms: float = 0.0,
    config: Optional[Mapping] = None,
) -> TelluricResult:
    """Fit telluric parameters on a bracketing early/solar-type flux standard.

    Called inside ``generate_response_file`` prior to response-spline fitting so
    both the standard spectrum is cleaned and its atmospheric/LSF parameters can
    serve as the ``3C`` prior for associated science targets.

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
        Loaded site telluric lookup table.
    vhelio_ms : float, optional
        Applied heliocentric velocity shift in ``m s^-1`` (default ``0.0``).
    config : mapping or None, optional
        Optional KHOSTspec configuration mapping containing a ``Telluric`` block.

    Returns
    -------
    TelluricResult
        Fitted standard-star telluric parameters and transmission array.
    """
    tcfg = dict((config or {}).get("Telluric") or {})
    bands_raw = tcfg.get("apply_bands")
    apply_bands = tuple(bands_raw) if bands_raw is not None else DEFAULT_APPLY_BANDS
    floor_raw = tcfg.get("transmission_floor")
    t_floor = float(floor_raw) if floor_raw is not None else 0.25

    wt = _to_topocentric_wavelength(wave_helio, vhelio_ms)
    if airmass is None or not math.isfinite(float(airmass)) or float(airmass) <= 0.0:
        return TelluricResult(np.ones_like(wt), 0.0, 0.0, 0.0, 0.0, 0.0, "skipped", lut.path.name, False)
    airmass = float(airmass)
    fl = np.asarray(flux, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool) & np.isfinite(fl) & (fl > 0)

    # 1. Fit O2-B (6858-6935 A) at known header airmass to determine (fw_o2, dl_o2).
    sel_o2 = ok & (wt >= 6858.0) & (wt <= 6935.0)
    if sel_o2.sum() < 15:
        return TelluricResult(np.ones_like(wt), 4.0, 4.0, 0.0, 4.0, 0.0, "skipped", lut.path.name, False)

    wo2 = wt[sel_o2]
    uo2 = (wo2 - 6896.5) / 38.5
    yo2 = fl[sel_o2] / max(float(np.median(fl[sel_o2])), 1e-30)

    best_fw_o2 = float(lut.fwhm_grid[len(lut.fwhm_grid) // 2])
    best_dl_o2 = 0.0
    best_err = math.inf
    for fw in lut.fwhm_grid:
        wg, prof = _interpolate_lut_profile(lut, "O2-B", "o2", airmass, float(fw))
        for dl in np.linspace(-2.2, 2.2, 31):
            tm = np.interp(wo2 - dl, wg, prof, left=1.0, right=1.0)
            err = _continuum_coupled_ssr(uo2, yo2, tm, deg=2)
            if err < best_err:
                best_err, best_fw_o2, best_dl_o2 = err, float(fw), float(dl)

    wg, prof = _interpolate_lut_profile(lut, "O2-B", "o2", airmass, best_fw_o2)
    for dl in best_dl_o2 + np.linspace(-0.16, 0.16, 9):
        tm = np.interp(wo2 - dl, wg, prof, left=1.0, right=1.0)
        err = _continuum_coupled_ssr(uo2, yo2, tm, deg=2)
        if err < best_err:
            best_err, best_dl_o2 = err, float(dl)

    # 2. Fit H2O-7200 (7150-7325 A) with fw_h2 bounded near/above fw_o2.
    sel_h2 = ok & (wt >= 7150.0) & (wt <= 7325.0)
    best_fw_h2 = best_fw_o2
    best_dl_h2 = best_dl_o2
    best_pwv_eff = 4.0 * airmass
    if sel_h2.sum() >= 20:
        wh2 = wt[sel_h2]
        uh2 = (wh2 - 7237.5) / 87.5
        yh2 = fl[sel_h2] / max(float(np.median(fl[sel_h2])), 1e-30)

        fw_cands = [float(f) for f in lut.fwhm_grid if best_fw_o2 - 0.1 <= f <= best_fw_o2 + 2.5]
        if not fw_cands:
            fw_cands = [best_fw_o2]

        best_eh = math.inf
        for fw in fw_cands:
            wg, prof = _interpolate_lut_profile(lut, "H2O-7200", "h2o", 6.0 * airmass, fw)
            for dl in best_dl_o2 + np.linspace(-2.0, 2.0, 21):
                tm = np.interp(wh2 - dl, wg, prof, left=1.0, right=1.0)
                err = _continuum_coupled_ssr(uh2, yh2, tm, deg=2)
                if err < best_eh:
                    best_eh, best_fw_h2, best_dl_h2 = err, fw, float(dl)

        wh2_sh = wh2 - best_dl_h2
        best_ep = math.inf
        for pe in (0.4, 1.2, 2.5, 4.2, 6.5, 9.5, 13.5, 19.0, 27.0, 38.0, 50.0):
            wg, prof = _interpolate_lut_profile(lut, "H2O-7200", "h2o", pe, best_fw_h2)
            tm = np.interp(wh2_sh, wg, prof, left=1.0, right=1.0)
            err = _continuum_coupled_ssr(uh2, yh2, tm, deg=2)
            if err < best_ep:
                best_ep, best_pwv_eff = err, float(pe)
        pwv_max = float(lut.h2o_pwv_grid[-1])
        refine_half = max(1.5, 0.22 * best_pwv_eff)
        pe_lo = float(np.clip(best_pwv_eff - refine_half, 0.2, pwv_max))
        pe_hi = float(np.clip(best_pwv_eff + refine_half, pe_lo, pwv_max))
        for pe in np.linspace(pe_lo, pe_hi, 13):
            wg, prof = _interpolate_lut_profile(lut, "H2O-7200", "h2o", float(pe), best_fw_h2)
            tm = np.interp(wh2_sh, wg, prof, left=1.0, right=1.0)
            err = _continuum_coupled_ssr(uh2, yh2, tm, deg=2)
            if err < best_ep:
                best_ep, best_pwv_eff = err, float(pe)

    trans = _evaluate_transmission(
        wt, airmass, best_pwv_eff, best_fw_o2, best_dl_o2, best_fw_h2, best_dl_h2,
        lut, apply_bands=apply_bands, t_floor=t_floor,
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
    """Fit target telluric transmission via the 3C+3B hybrid algorithm.

    Transfers instrumental LSF widths ``(fw_o2, fw_h2)`` and baseline atmospheric
    ``PWV`` from the bracketing flux standards (3C), then refines target flexure
    ``dl_o2`` on the ``O2-B`` core (``6862-6922 A``) and tracks intra-night
    ``PWV`` drift within ``+/-pwv_prior_rel_bound`` using a TiO-immune
    ``+/-16 A`` log high-pass filter on ``7166-7325 A`` (3B). Safe across O-type
    through M-giant/symbiotic spectra such as T CrB.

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
        Loaded site telluric lookup table.
    prior : mapping or None
        Interpolated bracketing-standard prior with keys ``"pwv"``, ``"fw_o2"``,
        ``"dl_o2"``, ``"fw_h2"``, and ``"dl_h2"`` from :func:`interpolate_prior`.
        If ``None`` or incomplete, correction is safely skipped.
    vhelio_ms : float, optional
        Applied heliocentric velocity shift in ``m s^-1`` (default ``0.0``).
    config : mapping or None, optional
        Optional KHOSTspec configuration mapping containing a ``Telluric`` block.

    Returns
    -------
    TelluricResult
        Hybrid-fitted telluric parameters and deterministic transmission array.
    """
    tcfg = dict((config or {}).get("Telluric") or {})
    bands_raw = tcfg.get("apply_bands")
    apply_bands = tuple(bands_raw) if bands_raw is not None else DEFAULT_APPLY_BANDS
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
        return TelluricResult(np.ones_like(wt), 0.0, 0.0, 0.0, 0.0, 0.0, "skipped", lut.path.name, False)
    airmass = float(airmass)

    p_pwv = float(prior["pwv"])
    fw_o2 = float(prior["fw_o2"])
    fw_h2 = float(prior["fw_h2"])
    p_dl_o2 = float(prior["dl_o2"])
    p_dl_h2 = float(prior["dl_h2"])

    fl = np.asarray(flux, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool) & np.isfinite(fl) & (fl > 0)

    # 1. Refine flexure shift dl_o2 within +/-dl_prior_bound on the sharp O2-B core.
    best_dl_o2 = p_dl_o2
    sel_o2 = ok & (wt >= 6862.0) & (wt <= 6922.0)
    if sel_o2.sum() >= 12:
        wo2 = wt[sel_o2]
        uo2 = (wo2 - 6892.0) / 30.0
        yo2 = fl[sel_o2] / max(float(np.median(fl[sel_o2])), 1e-30)
        wg, prof = _interpolate_lut_profile(lut, "O2-B", "o2", airmass, fw_o2)
        best_err = math.inf
        for dl in p_dl_o2 + np.linspace(-dl_prior_bound, dl_prior_bound, 31):
            tm = np.interp(wo2 - dl, wg, prof, left=1.0, right=1.0)
            # Degree-3 continuum absorbs M-giant TiO 6852 A band wings cleanly.
            err = _continuum_coupled_ssr(uo2, yo2, tm, deg=3)
            if err < best_err:
                best_err, best_dl_o2 = err, float(dl)

    # 2. Track intra-night PWV drift on 7166-7325 A (excluding TiO 7126/7159 A cliffs).
    best_dl_h2 = p_dl_h2 + (best_dl_o2 - p_dl_o2)
    pwv_nom_eff = p_pwv * airmass
    best_pwv_eff = pwv_nom_eff

    sel_h2 = ok & (wt >= 7166.0) & (wt <= 7325.0)
    if sel_h2.sum() >= 20:
        wh2 = wt[sel_h2]
        hp_obs = _log_highpass(wh2, np.log(np.maximum(fl[sel_h2], 1e-30)), half_win_A=16.0)

        wg, prof_nom = _interpolate_lut_profile(lut, "H2O-7200", "h2o", max(0.5, pwv_nom_eff), fw_h2)
        best_eh = math.inf
        dl_center = best_dl_h2
        dl_diff_bound = min(0.6, dl_prior_bound)
        for dl in dl_center + np.linspace(-dl_diff_bound, dl_diff_bound, 17):
            tm = np.interp(wh2 - dl, wg, prof_nom, left=1.0, right=1.0)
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
            wg, prof = _interpolate_lut_profile(lut, "H2O-7200", "h2o", float(pe), fw_h2)
            tm = np.interp(wh2_sh, wg, prof, left=1.0, right=1.0)
            hp_mod = _log_highpass(wh2, np.log(np.maximum(tm, 0.1)), half_win_A=16.0)
            diff = hp_obs - hp_mod
            err = float(np.dot(diff, diff))
            if err < best_ep:
                best_ep, best_pwv_eff = err, float(pe)

    trans = _evaluate_transmission(
        wt, airmass, best_pwv_eff, fw_o2, best_dl_o2, fw_h2, best_dl_h2,
        lut, apply_bands=apply_bands, t_floor=t_floor,
    )
    return TelluricResult(
        transmission=trans,
        pwv_zenith_mm=best_pwv_eff / max(airmass, 1.0),
        fw_o2=fw_o2,
        dl_o2=best_dl_o2,
        fw_h2=fw_h2,
        dl_h2=best_dl_h2,
        mode="hybrid_3c3b",
        lut_name=lut.path.name,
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


def combine_group_prior(loaded_responses: Sequence[Tuple]) -> Optional[Dict[str, float]]:
    """Aggregate median telluric parameters from a reference group's headers.

    Called inside ``_group_response`` to package standard-star telluric metadata
    for downstream target correction.

    Parameters
    ----------
    loaded_responses : sequence of tuple
        Sequence of ``(ArraySpectrum, samples, identifiers)`` tuples loaded from
        the reference group's ``.res.fits`` files.

    Returns
    -------
    dict or None
        Median prior dictionary with keys ``"pwv"``, ``"fw_o2"``, ``"dl_o2"``,
        ``"fw_h2"``, and ``"dl_h2"``, or ``None`` if telluric keywords are absent.
    """
    key_map = (
        ("pwv", "TELPWV"),
        ("fw_o2", "TELFWO2"),
        ("dl_o2", "TELDLO2"),
        ("fw_h2", "TELFWH2"),
        ("dl_h2", "TELDLH2"),
    )
    collected: Dict[str, list] = {k: [] for k, _ in key_map}
    for spec, _, _ in loaded_responses:
        if not bool(spec.header.get("TELCORR", False)):
            continue
        for key, hdr_key in key_map:
            if hdr_key in spec.header and math.isfinite(float(spec.header[hdr_key])):
                collected[key].append(float(spec.header[hdr_key]))
    if not all(collected[k] for k, _ in key_map):
        return None
    return {k: float(np.median(collected[k])) for k, _ in key_map}


def interpolate_prior(
    front_group: Mapping,
    back_group: Mapping,
    weight: float,
) -> Optional[Dict[str, float]]:
    """Linearly interpolate bracketing front and back reference-group priors.

    Parameters
    ----------
    front_group, back_group : mapping
        Group dictionaries returned by ``_group_response``.
    weight : float
        Airmass interpolation weight in ``[0, 1]`` (clamped if extrapolated).

    Returns
    -------
    dict or None
        Interpolated prior mapping for :func:`fit_target_telluric`, or ``None``
        when neither bracketing group carries telluric metadata.
    """
    p_front = front_group.get("telluric_prior")
    p_back = back_group.get("telluric_prior")
    if p_front is None and p_back is None:
        return None
    if p_front is None:
        return dict(p_back)
    if p_back is None:
        return dict(p_front)
    w = float(np.clip(weight, 0.0, 1.0))
    return {k: (1.0 - w) * float(p_front[k]) + w * float(p_back[k]) for k in p_front}


def write_telluric_header(header, result: TelluricResult) -> None:
    """Record telluric correction provenance keywords in a FITS header.

    Parameters
    ----------
    header : astropy.io.fits.Header
        Mutable FITS header of a ``.res.fits`` or ``_relflux_*.fits`` product.
    result : TelluricResult
        Telluric fit result returned by :func:`fit_standard_telluric` or
        :func:`fit_target_telluric`.
    """
    header["TELCORR"] = (bool(result.applied), "HITRAN2020 LUT telluric correction")
    header["TELMODE"] = (result.mode, "Telluric correction mode")
    header["TELPWV"] = (round(float(result.pwv_zenith_mm), 3), "Retrieved zenith PWV (mm)")
    header["TELFWO2"] = (round(float(result.fw_o2), 3), "Adopted O2-B LSF FWHM (A)")
    header["TELDLO2"] = (round(float(result.dl_o2), 4), "Adopted O2-B shift (A)")
    header["TELFWH2"] = (round(float(result.fw_h2), 3), "Adopted H2O-7200 LSF FWHM (A)")
    header["TELDLH2"] = (round(float(result.dl_h2), 4), "Adopted H2O-7200 shift (A)")
    header["TELLUT"] = (result.lut_name[:47], "Telluric LUT file")
