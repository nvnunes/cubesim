# Testing

This document is the source of truth for verification commands and completion
expectations in `cubesim`.

## Environment

Use the local `./.conda` environment for Python commands and test runs unless a
specific workflow requires something else.

For fresh clones, create or activate a Python 3.12+ environment at `./.conda`
with your preferred environment manager, then install `cubesim` in editable
mode with the `dev` and `docs` extras.

Refresh the local editable install when dependencies or metadata change with:

```bash
./.conda/bin/python -m pip install -e ".[dev,docs]"
```

## Canonical Verification Commands

Run the full test suite with:

```bash
./.conda/bin/python -m pytest -q
```

Build the public documentation and generated API reference in strict mode:

```bash
./.conda/bin/mkdocs build --strict
```

The real Hybrid integration test in `tests/test_hybrid.py` runs with the
optional `cubesim[hybrid]` extra. The remaining Hybrid boundary tests run in
the base environment.

The equivalence tests in `tests/dispatch/test_etc.py` run the same request
through `Etc.run()` with the float64 reference and each available alternate.
The tests check which implementations ran. The rotating-source tests include
MPS when the optional `mps` extra and an MPS device are available.
The tests cover point-source detector resampling and rotating Sérsic
sources with a line near the band edge or with continuum, with and without
halo expansion. Each dispatch declares its own comparison. The MPS test
requires a direct comparison of the rotating cube and verifies that
spatial resampling and detector overlap weights run on CPU.

## Completion Expectations

Add or adjust tests with every behavior change.

Finish with the full test suite for changes that affect:

- package-root exports
- ETC input or PSF contract validation
- instrument-data loading or PSF normalization behavior
- compute preconditions or result behavior
- README or docs examples that describe public API use
- generated API-reference docstrings or MkDocs navigation

Prefer tests of externally visible behavior over tests coupled to internal
structure.

The full suite executes the root README quickstart and every code cell in
the bundled example notebooks from isolated temporary copies. Keep those
examples runnable without relying on generated files or state left in the
repository.

Preserve science-visible behavior unless a change is explicitly intended and
documented.
