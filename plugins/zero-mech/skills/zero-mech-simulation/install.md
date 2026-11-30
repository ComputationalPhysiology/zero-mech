# Installing zero-mech

zero-mech is pure Python on top of sympy, and installs from PyPI on Linux, macOS and Windows (its
CI tests Python 3.10–3.13 on all three). Ask before installing anything.

```bash
python -m pip install zero-mech numpy               # the package; numpy for arrays and the thick walls
python -m pip install "zero-mech[examples]"         # + scipy, matplotlib, gotranx, numba, tqdm, ipython: the examples
```

On Windows use `py -m pip` if `python` is not on the path; the quoting is the same in PowerShell.

- **numpy is not a dependency** of the package itself (only sympy is). Without it the ventricles
  evaluate scalars with `math`, and `ThickSphere` and `ThickCylinder` raise `ImportError`. Install
  it with the package, or take the `examples` extra, which includes it.
- **zero-mech 0.3.0 from PyPI installs a `gotranx` command** of its own (fixed in the repository
  after 0.3.0). If gotranx is installed too, uninstalling or reinstalling zero-mech deletes
  gotranx's `gotranx` command; reinstall gotranx (`python -m pip install --force-reinstall
  --no-deps gotranx`) to get it back. Without gotranx the command fails with
  `ModuleNotFoundError`.
<!-- verified: the zero_mech-0.3.0 wheel from PyPI: Requires-Python >=3.10, Requires-Dist sympy only, entry_points.txt console_scripts gotranx = gotranx.cli:app; reinstalling zero-mech from a checkout without the entry point deleted /dolfinx-env/bin/gotranx (recorded in zero-mech's RECORD), and pip install --force-reinstall --no-deps gotranx==2.10.0 restored it; ThickSphere._setup raises ImportError when numpy is missing (read in thick_wall.py) -->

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
| arrays of volumes, the thick walls | numpy | `python -c "import numpy"` |
| root finding, time integration (`solve_ivp`), fitting | scipy | `python -c "import scipy"` |
| figures | matplotlib | `python -c "import matplotlib"` |
| active tension from calcium | crossbridge (Land2017 and others; see the crossbridge-models skill) | `python -c "import crossbridge"` |
| a closed-loop circulation | circulation (Regazzoni2020; see the circulation-simulation skill) | `python -c "import circulation.regazzoni2020"` |
| a cell model from an `.ode` file (the examples' ToR-ORd–Land) | gotranx, and numba for speed | `python -c "import gotranx, numba"` |
