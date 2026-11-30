"""The ToR-ORd model of the human ventricular action potential coupled to the Land model of
contraction, composed with gotranx from the published models (fetched by odezoo) and the glue
file ``torord_land.glue.ode`` next to this file.

Time is in ms, calcium (``cai``) in mM, the active tension ``Ta`` in kPa. The mechanics enters
through the parameters ``lmbda`` (fibre stretch) and ``dLambda`` (its rate, per ms).

``load()`` returns the coupled model, ``load("zeta")`` or ``load("cai")`` the same model with a
component ``mechanics`` split off (the Land states that see the stretch, or all of Land), and
``generate`` writes Python code for a model into ``generated/`` and imports it. Both are cheap
enough (a few seconds) to run every time, so the code never goes stale.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import gotranx
import odezoo

HERE = Path(__file__).parent
GLUE = HERE / "torord_land.glue.ode"
TORORD = ("torord_dyn_cl", "github-11e463d")
LAND = ("land_2017", "github-6e5a5aa")

# Which variables cross between the two parts of a split model. "zeta": the mechanics part holds
# the distortion states Zs and Zw, which follow the stretch rate; "cai": it holds all of Land,
# fed by the calcium.
SPLITS = {
    "zeta": {"inputs": ["S", "W"], "outputs": ["Zs", "Zw", "Ta"]},
    "cai": {"inputs": ["cai"], "outputs": ["Ta", "J_TRPN"]},
}


def recipe() -> dict:
    return {
        "time_unit": "ms",
        "glue": GLUE.name,
        "parts": [
            {"name": "ep", "file": str(odezoo.get(TORORD[0], version=TORORD[1])), "time_unit": "ms"},
            {
                "name": "land",
                "file": str(odezoo.get(LAND[0], version=LAND[1])),
                "time_unit": "s",
                # Names ToR-ORd also uses
                "rename": {"a": "a_land", "h": "h_land", "dLambda": "dLambda_land"},
            },
        ],
    }


def load(split: str | None = None) -> gotranx.ode.ODE:
    """The coupled model, or with the component ``mechanics`` split off (``"zeta"`` or
    ``"cai"``, see ``SPLITS``)."""
    ode = gotranx.compose(recipe(), base_dir=HERE)
    if split is not None:
        ode = ode.split("mechanics", **SPLITS[split])
    return ode


def generate(ode: gotranx.ode.ODE, name: str, folder: Path | str = "generated", **kwargs) -> ModuleType:
    """Write Python code for ``ode`` to ``folder/name.py`` and import it. ``kwargs`` go to
    ``gotranx.cli.gotran2py.get_code`` (``scheme``, ``missing_values``, ``shape``, ...)."""
    path = Path(folder) / f"{name}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(gotranx.cli.gotran2py.get_code(ode, **kwargs))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
