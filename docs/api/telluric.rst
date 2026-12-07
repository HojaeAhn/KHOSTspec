Telluric LUT and hybrid correction
==================================

Build and cache site-specific continuous full-range HITRAN2020 multi-layer
exact-Voigt transmission lookup tables, jointly fit atmospheric and LSF
parameters on bracketing flux standards, and apply TiO-safe hybrid telluric
correction to science targets. See :doc:`../configuration` for ``Telluric``
settings and :doc:`../outputs` for FITS header provenance keywords, the
``TELLURIC`` column, and quality bit ``2048``.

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

.. autofunction:: extract_header_jd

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

.. autofunction:: _interpolate_column_slice

.. autofunction:: _interpolate_lut_profile

.. autofunction:: _evaluate_species_varying_fwhm

.. autofunction:: _continuum_coupled_ssr

.. autofunction:: _log_highpass

.. autofunction:: _to_topocentric_wavelength

.. autofunction:: _evaluate_transmission

.. autofunction:: _refine_o2_continuous

.. autofunction:: _fit_h2o_joint

.. autofunction:: _collect_boundary_flags
