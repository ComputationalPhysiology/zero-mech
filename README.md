# ZeroMech - A 0D mechanics simulator

In this repo we implement simple 0D mechanics simulator.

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
Check of the [documentation](https://computationalphysiology.github.io/zero-mech/) for examples on how to use the simulator.

## Live demos
All demos can be run with [jupyterlite](https://jupyterlite.readthedocs.io/en/stable/) by going to https://computationalphysiology.github.io/zero-mech/lite

> [!NOTE]
> If you have issues running the demos in jupyterlite you can first try to restart the kernel by clicking the "Restart kernel" button in the toolbar. If you have issues with missing packages you can try to install the packages by running the following command in a code cell `%pip install package_name`


## Using zero-mech with an AI agent

The `zero-mech-simulation` skill (installed as above) turns a coding agent into a guide for 0D
cardiac mechanics. It

- checks that zero-mech is installed (0.3 or later), and what else the plan needs (numpy, scipy,
  matplotlib, crossbridge, circulation, gotranx);
- asks you, one question at a time, about your goal, the material and its parameters, the
  geometry, the active tension and what the ventricle pumps against;
- proposes alternatives with measured trade-offs (neo-Hookean or Holzapfel-Ogden; a spherical
  ventricle, TriSeg or the exact thick walls; a prescribed tension, crossbridge's Land2017 or a
  cell model's `.ode` file; the examples' own circuits or circulation's closed-loop Regazzoni2020)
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
