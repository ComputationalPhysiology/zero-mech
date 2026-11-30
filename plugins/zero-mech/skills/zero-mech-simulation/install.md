# Installing zero-mech

zero-mech is pure Python on top of sympy, and installs from PyPI on Linux, macOS and Windows (its
CI tests Python 3.10–3.13 on all three). Ask before installing anything.

```bash
python -m pip install zero-mech numpy               # the package (numpy: see below)
python -m pip install "zero-mech[examples]"         # + scipy, matplotlib, gotranx, odezoo, numba, tqdm, ipython: the examples
```

On Windows use `py -m pip` if `python` is not on the path; the quoting is the same in PowerShell.

- **numpy**: zero-mech 0.3.0 depends on sympy only, and without numpy its ventricles evaluate
  scalars with `math` and `ThickSphere` and `ThickCylinder` raise `ImportError`; install numpy with
  it. After 0.3.0 numpy is a dependency.
- **zero-mech 0.3.0 from PyPI installs a `gotranx` command** of its own (fixed in the repository
  after 0.3.0). If gotranx is installed too, uninstalling or reinstalling zero-mech deletes
  gotranx's `gotranx` command; reinstall gotranx (`python -m pip install --force-reinstall
  --no-deps gotranx`) to get it back. Without gotranx the command fails with
  `ModuleNotFoundError`.
<!-- verified: the zero_mech-0.3.0 wheel from PyPI: Requires-Python >=3.10, Requires-Dist sympy only, entry_points.txt console_scripts gotranx = gotranx.cli:app; reinstalling zero-mech from a checkout without the entry point deleted /dolfinx-env/bin/gotranx (recorded in zero-mech's RECORD), and pip install --force-reinstall --no-deps gotranx==2.10.0 restored it; ThickSphere._setup raises ImportError when numpy is missing (read in thick_wall.py of 0.3.0, not run); numpy in pyproject.toml's dependencies after 0.3.0 -->

From a checkout (to run the examples, or for the latest changes):

```bash
git clone https://github.com/ComputationalPhysiology/zero-mech
cd zero-mech
python -m pip install -e ".[examples]"
```

## Checking what is installed

```bash
python -c "import importlib.metadata as m, zero_mech as z; print(m.version('zero_mech'), z.__file__, hasattr(z, 'ThickSphere'), hasattr(z, 'StretchActiveStress'))"
```

The package has no `__version__`; ask the installed metadata, as above. This skill describes 0.3:
`ThickSphere`, `ThickCylinder` and `StretchActiveStress` are new in 0.3 (the two `hasattr` checks
print `False` on 0.2), and `SphericalVentricle` and `TriSeg` in 0.2. The printed path says whether
the package comes from a checkout (`.../src/zero_mech`) or from site-packages. If something the
plan needs is missing, upgrade (`python -m pip install -U zero-mech`) after asking.
<!-- verified: git log v0.2.0..v0.3.0 adds StretchActiveStress (a4771e2) and ThickCylinder/ThickSphere (8fdf9ff); v0.2.0's __init__ exports SphericalVentricle and TriSeg; zero_mech.__version__ does not exist in 0.3.0; the command run on the 0.3.0 checkout -->

## The optional pieces

| For | Needs | Check |
|---|---|---|
| arrays of volumes, the thick walls (zero-mech 0.3.0; a dependency after it) | numpy | `python -c "import numpy"` |
| root finding, time integration (`solve_ivp`), fitting | scipy | `python -c "import scipy"` |
| figures | matplotlib | `python -c "import matplotlib"` |
| the examples' cell model (ToR-ORd–Land, composed from published files) | gotranx 2.11 or later, odezoo, and numba for speed | `python -c "import gotranx, odezoo, numba; print(hasattr(gotranx, 'compose'))"` |

A contraction model or a calibrated closed-loop circulation comes from another package; see
[circulation.md](circulation.md) and the related skills in SKILL.md.
