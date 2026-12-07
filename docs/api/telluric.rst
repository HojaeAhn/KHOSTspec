Telluric LUT and 3C+3B hybrid correction
========================================

Build and cache site-specific HITRAN2020 multi-layer Voigt transmission lookup
tables, fit atmospheric and LSF parameters on bracketing flux standards, and
apply TiO-safe 3C+3B hybrid telluric correction to science targets. See
:doc:`../configuration` for ``Telluric`` settings and :doc:`../outputs` for
FITS header provenance keywords.

.. currentmodule:: telluric

Public interfaces and helpers
-----------------------------

.. autoclass:: TelluricLUT

.. autoclass:: TelluricResult

.. autofunction:: default_line_list_path

.. autofunction:: load_hitran_lines

.. autofunction:: build_telluric_lut

.. autofunction:: ensure_telluric_lut

.. autofunction:: load_telluric_lut

.. autofunction:: fit_standard_telluric

.. autofunction:: fit_target_telluric

.. autofunction:: apply_telluric_correction

.. autofunction:: combine_group_prior

.. autofunction:: interpolate_prior

.. autofunction:: write_telluric_header

Internal implementation helpers
-------------------------------

Names beginning with an underscore document implementation details.
They may change without preserving an external calling contract.

.. autofunction:: _build_atmosphere_layers

.. autofunction:: _wavenumber_to_air_wavelength

.. autofunction:: _compute_optical_depth

.. autofunction:: _convolve_to_lut_grid

.. autofunction:: _bracket_grid_index

.. autofunction:: _interpolate_lut_profile

.. autofunction:: _continuum_coupled_ssr

.. autofunction:: _log_highpass

.. autofunction:: _to_topocentric_wavelength

.. autofunction:: _evaluate_transmission
