# PSF Diagnostics

Import diagnostics from its public submodule:

```python
import cubesim.diagnostics as diagnostics
```

`psf_stats()` uses AO Core through the optional `cubesim[stats]` extra and
measures the retained `result.psf`. The
returned `PsfStats` contains Strehl when full Hybrid metadata is available,
geometric-mean FWHM, and ensquared energy at the requested square-aperture
widths. Ensquared energy uses the retained stamp's total flux as its
reference, including when the calculation uses halo extrapolation. See the
[Python API guide](../api.md#measure-the-psf) for an example.

::: cubesim.diagnostics
    options:
      members_order: source
      show_root_heading: true
      show_source: false
