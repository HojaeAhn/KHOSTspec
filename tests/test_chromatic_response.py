"""Portable checks for asymmetric, exposure-specific response calibration."""
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import speclibparallel as sl


@pytest.mark.parametrize("left,right,offset", [(1., 3., 2.), (3., 1., -2.), (2., 2., .75)])
def test_line_moments(left, right, offset):
    """Recover the requested centroid and skewness from an unresolved line."""
    w = 5000. + np.arange(-720, 721) * .04
    op, mass = sl._clsf_operator(w, w, np.ones(len(w), bool), left, right, offset)
    line = op[:, len(w) // 2].toarray().ravel()
    line /= line.sum()
    delta = np.dot(w - 5000., line)
    var = np.dot((w - 5000. - delta)**2, line)
    skew = np.dot((w - 5000. - delta)**3, line) / var**1.5
    assert delta == pytest.approx(offset, abs=2.e-5)
    assert skew == pytest.approx(sl._clsf_standardized_skewness(left, right), abs=1.e-4)
    assert np.all(op.data >= 0)
    assert .99999 < mass[len(w) // 2] <= 1. + 1.e-10


def test_bad_cell():
    """Exclude invalid samples without losing information about unsupported regions."""
    w = np.linspace(4000., 4100., 161)
    flux = np.full(len(w), 3.)
    flux[71:89] = np.nan
    valid = np.isfinite(flux)
    op, mass = sl._clsf_operator(w, w, valid, 2., 3., 0.)
    assert 0. < mass[80] < .1 and np.max(mass) > .999
    np.testing.assert_allclose(op @ flux, 3., atol=1.e-12)
    assert not op[:, ~valid].nnz
    assert mass[0] < .7 and mass[-1] < .7
    with pytest.raises(ValueError):
        sl._clsf_operator(w, w, valid, 0., 2., 0.)


def test_match_different_resolutions():
    """Require both cross-convolved spectra to agree even with a displaced red wing."""
    w = 4500. + np.linspace(-50., 50., 1001)
    valid = np.ones(len(w), bool)
    observed, _ = sl._clsf_operator(w, w, valid, 1.4, 3.3, 2.1)
    library, _ = sl._clsf_operator(w, w, valid, 4., 4., 0.)
    line = 1. - .45 * np.exp(-.5 * ((w - 4500.) / 1.8)**2)
    interior = (w > 4475.) & (w < 4525.)
    assert np.max(np.abs(observed @ line - library @ line)) > .05
    np.testing.assert_allclose((library @ (observed @ line))[interior],
                               (observed @ (library @ line))[interior], atol=2.e-8, rtol=0.)


def test_balmer_config():
    """Check mask omission, adaptive widths, telluric gaps, and invalid keys."""
    w = np.linspace(3600., 7400., 4000)
    opts = dict(balmer_widths_A={"H-delta": 0., "H8": 4.}, balmer_min_fwhm=1.2,
                balmer_track_centroid=True)
    model = dict(delta=np.full(len(w), 1.5), fwhm=w * .005)
    lines = sl._clsf_lines(sl.DEFAULT_LINES, opts, w, model)
    assert lines["H8"]["center"] == 3889.05 + 1.5
    assert lines["H8"]["width"] == pytest.approx(3889.05 * .006)
    assert "H-delta" not in lines and "H-delta" in sl.DEFAULT_LINES
    assert lines["H2O"] == sl.DEFAULT_LINES["H2O"]
    with pytest.raises(ValueError):
        sl._clsf_lines({}, {"balmer_widths_A": {"H-blah": 12.}}, w, model)
    with pytest.raises(ValueError):
        sl._clsf_lines({}, opts, w, None)


def _write_lamp(path, wave, lines, sign, origin=3600.):
    """Simulate isolated lamp lines with wavelength-dependent widths and signed asymmetry."""
    flux = np.full(len(wave), 100.)
    for line in lines:
        x = (line - 4200.) / 3000.
        sigma = 2.2 + .95 * x + .35 * sign
        imbalance = sign * (.13 + .1 * x)
        width = sigma * np.where(wave < line, 1. - imbalance, 1. + imbalance)
        flux += 2.e4 * np.exp(-.5 * ((wave - line) / width)**2)
    header = fits.Header({"WLCAL0": origin, "WLCAL1": 1.})
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(flux, header, name="FLUX_ADU"),
                  fits.ImageHDU(np.zeros(len(wave), np.uint8), name="MASK")]).writeto(path)
    return path


@pytest.fixture
def standard(tmp_path):
    """Construct a self-contained standard observation and a library with no explicit FWHM."""
    w = np.arange(3600., 7500.)
    flux = np.ones(len(w))
    for center in (3835., 3889., 3970., 4102., 4340., 4861., 6563.):
        flux -= .33 * np.exp(-.5 * ((w - center) / 11.)**2)
    template = fits.BinTableHDU.from_columns([
        fits.Column(name="WAVELENGTH", format="D", array=w[::5]),
        fits.Column(name="FLUX", format="D", array=flux[::5]),
        fits.Column(name="STATERROR", format="D", array=np.zeros_like(w[::5])),
    ])
    (tmp_path / "pickles").mkdir()
    fits.HDUList([fits.PrimaryHDU(), template]).writeto(tmp_path / "pickles" / "test.fits")
    header = fits.Header({"OBJECT": "Test", "CRVAL1": w[0], "CDELT1": 1.,
                          "WLCAL0": w[0], "WLCAL1": 1.})
    path = tmp_path / "test.ec_dc.fits"
    flux *= 1. + .2 * (w - 5500.) / 2000.
    fits.HDUList([fits.PrimaryHDU(flux, header),
                  fits.ImageHDU(np.full(len(w), 1.e-5), name="VARIANCE")]).writeto(path)
    lines = np.arange(4200., 7350., 105.)
    catalog = tmp_path / "catalog.csv"
    np.savetxt(catalog, lines, delimiter=",")
    config = {"Wavecal": {"refpath": str(catalog)}, "Resgen": {"mc_samples": 8},
              "Telluric": {"enabled": False}}
    refs = {"Test": {"template": "pickles", "template_file": "test", "wavelength_medium": "air"}}
    kwargs = dict(sci_dc_path=path, references=refs, refpath=tmp_path, config=config)
    return kwargs, w, lines


@pytest.mark.filterwarnings("ignore:.*pre-resampling noise provenance missing:RuntimeWarning")
def test_per_exposure_response(standard, tmp_path):
    """Recover distinct LSFs from two arcs and verify response products and MC support."""
    kwargs, wave, lines = standard
    widths = []
    for sign in (-1, 1):
        arc = _write_lamp(tmp_path / f"arc{sign}.ec.fits", wave, lines, sign)
        folder = tmp_path / str(sign)
        result = sl.generate_response_file(**kwargs, arc_ec_path=arc, output_dir=folder)
        assert Path(result["path"]).parent == folder
        with fits.open(result["path"], checksum=True) as hdus:
            header = hdus[0].header
            assert header["LSFMODE"] == "SPLIT_XCONV" and header["LSFMATCH"]
            assert header["LSFARC"] == arc.name and header["TPLREST"] == 500.
            assert header["RSORDER"] == 49 and header["HMBETA"] == 16.
            assert header["HMDELTA"] == 0. and header["HMEPS"] == 58.
            assert "H-delta" not in hdus["RESP_MASKS"].data["NAME"]
            grid = hdus["LSF_GRID"].data
            good = hdus["MASK"].data == 0
            assert len(grid) == len(good) and np.all(grid["SUPPORTED"][good])
            assert hdus["MC_RESPONSE"].data.shape == (8, len(good))
            assert np.isfinite(hdus["MC_RESPONSE"].data[:, good]).all()
            assert hdus["LSF_NODES"].data["FITTED"][:3].sum() == 3
            middle = (grid["WAVE_A"] > 4600.) & (grid["WAVE_A"] < 7000.)
            assert (sign * grid["SKEWNESS"][middle] > .1).all()
            assert np.ptp(grid["SKEWNESS"][middle]) > .03
            assert np.ptp(grid["FWHM_A"][middle]) > 1.
            widths.append(np.median(grid["FWHM_A"][middle]))
    assert widths[1] - widths[0] > 1.


@pytest.mark.filterwarnings("ignore:.*pre-resampling noise provenance missing:RuntimeWarning")
def test_arc_failure_modes(standard, tmp_path):
    """Do not reuse mismatched arcs, and make a lack of usable lines explicit."""
    kwargs, wave, lines = standard
    bad = _write_lamp(tmp_path / "wrong.ec.fits", wave, lines, 1, origin=3601.)
    weak = _write_lamp(tmp_path / "weak.ec.fits", wave, lines[:6], 1)
    settings = kwargs["config"]["Resgen"]
    with pytest.raises(sl.ResponseError, match="does not match"):
        sl.generate_response_file(**kwargs, arc_ec_path=bad)
    with pytest.warns(RuntimeWarning, match="using legacy path"):
        inputs = sl._read_response_inputs(**kwargs, arc_ec_path=weak)
    assert inputs[5] is None
    settings["lsf_mode"] = "chromatic"
    with pytest.raises(sl.ResponseError, match="Fewer than 12"):
        sl.generate_response_file(**kwargs, arc_ec_path=weak)
    with pytest.raises(sl.ResponseError, match="requires a matching arc"):
        sl.generate_response_file(**kwargs)
    assert not (tmp_path / "test.res.fits").exists()


@pytest.mark.filterwarnings("ignore:.*pre-resampling noise provenance missing:RuntimeWarning")
def test_explicit_settings_and_legacy(standard, tmp_path):
    """Honor explicit spline settings, library resolution, and the Gaussian compatibility path."""
    kwargs, wave, lines = standard
    arc = _write_lamp(tmp_path / "good.ec.fits", wave, lines, 1)
    settings = kwargs["config"]["Resgen"]
    settings.update(order=32, lines={"H-beta": {"center": 4861., "width": 35.}})
    kwargs["references"]["Test"]["fwhm_angstrom"] = 6.
    for mode in ("chromatic", "legacy"):
        settings["lsf_mode"] = mode
        result = sl.generate_response_file(**kwargs, arc_ec_path=arc)
        with fits.open(result["path"]) as hdus:
            header = hdus[0].header
            assert header["RSORDER"] == 32 and header["HMBETA"] == 35.
            assert "TPLREST" not in header
            if mode == "chromatic":
                np.testing.assert_allclose(hdus["LSF_GRID"].data["TPL_FWHM_A"], 6.)
            else:
                assert "LSF_GRID" not in hdus
                assert header["LSFMODE"] == "GAUSSIAN_ARC_APPROX"
