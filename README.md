# ZeroMech - A 0D mechanics simulator

zero-mech is a Python package for zero-dimensional (0D) mechanics of cardiac tissue and of the
ventricles. It writes the constitutive models used in 3D cardiac mechanics as **symbolic sympy
expressions**, so that you can inspect them, evaluate them in microseconds, or generate code from
them, without a finite element mesh.

With it you can

- **build a material model** from parts: a hyperelastic law (neo-Hookean or Holzapfel–Ogden),
  incompressible or compressible, with active stress along the fibres (the conventions of
  [fenicsx-pulse](https://github.com/finsberg/fenicsx-pulse));
- **compute stresses** (first and second Piola–Kirchhoff, Cauchy) in standard experiments:
  uniaxial tension, equibiaxial stretch and simple shear;
- **turn a wall into a cavity pressure**: a spherical left ventricle (one-fibre model), and the
  TriSeg model of the left and right ventricle interacting through the septum, both as
  pressure–volume relations that a 0D circulation can use;
- **verify a 3D solver** against exact solutions for a thick-walled sphere and cylinder;
- **couple mechanics to a cell model**, as in the examples, which drive a fibre or a ventricle
  with the ToR-ORd and Land models through [gotranx](https://github.com/finsberg/gotranx).

Units are those of the parameters: the defaults are in kPa, and volumes can be in any unit
(mL in the examples).

### Example

```python
import sympy as sp
import zero_mech

# A material law as an expression: neo-Hookean (mu = 15 kPa), incompressible
model = zero_mech.Model()
experiment = zero_mech.experiments.uniaxial_tension()
sigma = model.cauchy_stress(experiment.F)
axial = sp.simplify(sigma[0, 0] - sigma[1, 1])  # axial stress with traction-free sides
print(axial)  # 1.0*mu*(λ**3 - 1)/λ
print(axial.subs({model["mu"]: 15.0, experiment["λ"]: 1.1}))  # 4.51 kPa

# A spherical left ventricle with a Holzapfel-Ogden wall
wall = zero_mech.Model(material=zero_mech.material.HolzapfelOgden())
lv = zero_mech.SphericalVentricle(
    wall,
    V0=50.0,  # unloaded cavity volume, mL
    Vw=150.0,  # wall volume, mL
    parameters={"a": 0.3, "b": 5.0, "a_f": 1.0, "b_f": 4.0, "a_s": 0.0, "a_fs": 0.0},  # kPa
)
kPa_to_mmHg = 7.50062
print(lv.pressure(120.0) * kPa_to_mmHg)  # passive filling pressure at 120 mL: 12.3 mmHg
print(lv.pressure(120.0, Ta=60.0) * kPa_to_mmHg)  # with 60 kPa of active tension: 144.7 mmHg
print(lv.stretch(120.0))  # fibre stretch: 1.19
```

The [documentation](https://computationalphysiology.github.io/zero-mech/) has worked examples:
stress–strain curves, PV loops of one and two ventricles, the Frank–Starling mechanism,
electromechanics and growth.

## Install
You can install the package with python
```
python3 -m pip install zero-mech
```

### AI agent skill

zero-mech ships an [agent skill](https://agentskills.io) that helps you build 0D cardiac mechanics
models: it checks your environment, asks what you want to model (stress-strain curves, a ventricle
and its PV loop, two interacting ventricles, electromechanics, a reference for a 3D solver),
proposes a material, a geometry, a source of active tension and a circulation, and builds and
checks the simulation.

- **Claude Code:** `/plugin marketplace add ComputationalPhysiology/zero-mech` then
  `/plugin install zero-mech@zero-mech`
- **Other agents** (Codex, Gemini CLI, GitHub Copilot, Cursor, OpenCode, ...):
  `npx skills add ComputationalPhysiology/zero-mech --skill zero-mech-simulation`
- **Manually:** copy [`plugins/zero-mech/skills/zero-mech-simulation`](https://github.com/ComputationalPhysiology/zero-mech/tree/main/plugins/zero-mech/skills/zero-mech-simulation)
  into your agent's skills directory (e.g. `~/.claude/skills/`).

See the section "Using zero-mech with an AI agent" below.

## Quick start
Check out the [documentation](https://computationalphysiology.github.io/zero-mech/) for examples on how to use the simulator.

## Live demos
All demos can be run with [jupyterlite](https://jupyterlite.readthedocs.io/en/stable/) by going to https://computationalphysiology.github.io/zero-mech/lite

> [!NOTE]
> If you have issues running the demos in jupyterlite you can first try to restart the kernel by clicking the "Restart kernel" button in the toolbar. If you have issues with missing packages you can try to install the packages by running the following command in a code cell `%pip install package_name`


## Using zero-mech with an AI agent

The `zero-mech-simulation` skill (installed as above) turns a coding agent into a guide for 0D
cardiac mechanics. It

- checks that zero-mech is installed (0.3 or later), and what else the plan needs (scipy,
  matplotlib, gotranx);
- asks you, one question at a time, about your goal, the material and its parameters, the
  geometry, the active tension and what the ventricle pumps against;
- proposes alternatives with measured trade-offs (neo-Hookean or Holzapfel-Ogden; a spherical
  ventricle, TriSeg or the exact thick walls; a prescribed tension, a contraction model or the
  examples' composed cell model; the examples' own circuits or a calibrated circulation model)
  and recommends one;
- writes the model as a script, checks it is periodic, physiological and converged in the time
  step, and hands over the curves or PV loop against your targets;
- knows the common pitfalls (default Holzapfel-Ogden parameters far too stiff for a ventricle,
  the stress measure of an active tension, kPa against mmHg, a tension without length dependence
  or without active stiffness collapsing the loop);
- never installs anything without asking.

Describe what you want, for example

> Make a spherical left ventricle with a Holzapfel-Ogden wall beat against a closed-loop circulation

and the agent loads the skill on its own; or invoke it explicitly
(`/zero-mech:zero-mech-simulation` in Claude Code, `/zero-mech-simulation` if you copied the
folder). Update it with `/plugin marketplace update zero-mech` or `npx skills update`.

## License
MIT

## Author
- Henrik Finsberg
