# Gotchas

Each entry: what happens, why, what to do instead. The comment under each says what was run
(zero-mech 0.3.0, crossbridge 0.6.0 from its main branch, circulation 0.4.0, gotranx 2.10, sympy
1.14, Linux).

## The default Holzapfel–Ogden parameters make a ventricle of stone

**What happens:** a spherical ventricle (`V0` 50, `Vw` 150 mL) with `HolzapfelOgden()` defaults
needs 936 mmHg to hold 120 mL.
**Why:** the defaults are Holzapfel and Ogden's fit to shear tests on excised tissue, at strains
where the exponential terms are still small; a filling ventricle stretches its fibres by 15–25 %.
**Do instead:** use parameters meant for a whole ventricle and say where they come from. The
examples' illustrative set `{"a": 0.3, "b": 5.0, "a_f": 1.0, "b_f": 4.0, "a_s": 0.0, "a_fs": 0.0}`
(kPa) gives 12 mmHg at 120 mL; fit to an end-diastolic pressure–volume relation if you have one.
<!-- verified: basics.py: defaults 936.3 mmHg, the examples' set 12.3 mmHg at 120 mL -->

## A spherical ventricle with the default size

**What happens:** `SphericalVentricle(model)` is a ventricle of 1 mL with a 1 mL wall.
**Why:** `V0` and `Vw` default to 1.
**Do instead:** always pass `V0` and `Vw` (or use `SphericalVentricle.from_radius(R0, h0)`).
<!-- verified: SphericalVentricle().V0 == SphericalVentricle().Vw == 1.0 -->

## The tension is in the wrong stress measure

**What happens:** a tension from a contraction model gives a different pressure than intended,
or a wall model with its own active part gives a different pressure for the same number.
**Why:** a ventricle's `Ta` is a Cauchy stress along the fibres. crossbridge's tensions are forces
per reference area (Cauchy = `λ Ta`); fenicsx-pulse's default `invariant` formulation and
zero-mech's `ActiveStress` treat `Ta` as a second Piola–Kirchhoff stress (Cauchy = `λ² Ta`). A
`Model(active=ActiveStress())` wall adds its own `Ta` through the strain energy, along one fixed
direction and equally in every TriSeg wall.
**Do instead:** convert to Cauchy before passing it, say which convention you assumed, and give
the ventricle a passive model (the classes warn when the model has an active part). In a closed
loop the convention moved ESV by 2 mL; in a free fibre it moves the stretch by 0.02.
<!-- verified: land_lv.py at dt 0.5 ms: ESV 51.6 / 50.6 / 49.9 mL; materials.py free fibre 0.843 vs 0.820; the UserWarning for Model(active=ActiveStress()) (basics.py) -->

## Pressures in kPa where mmHg is expected

**What happens:** a ventricle in circulation fills to absurd volumes or never opens its valves.
**Why:** zero-mech returns the pressure in the unit of the material parameters (kPa for the
defaults); circulation works in mmHg.
**Do instead:** multiply by 7.50062 (kPa to mmHg) in the pressure function, and state the unit at
every boundary. Calcium is a second trap: crossbridge takes µM, most cell models (ToR-ORd) give
mM.
<!-- verified: the circulation.md runs use * 7.50062; the calcium units in crossbridge's skill (coupling.md) and ToRORd_dynCl_endo.ode (cai in mM) -->

## Substituting by name leaves the stretch in the expression

**What happens:** `T.subs({"λ": 1.1})` returns an expression that still contains `λ` (and
`float(...)` raises `TypeError`); `T.subs({"mu": 15})` works.
**Why:** the experiments' symbols carry assumptions (`λ` is real and positive), and sympy treats
`Symbol("λ")` without them, which a string becomes, as a different symbol.
**Do instead:** substitute the symbols themselves: `experiment["λ"]`, `model["p"]`,
`material.default_parameters()`.
<!-- verified: T.subs({"λ": 1.1}).free_symbols == {mu, λ, p}; T.subs({"mu": 15}).free_symbols == {λ, p} -->

## Uniaxial tension that is not uniaxial

**What happens:** a stress–stretch curve from `uniaxial_tension` with `p` taken from one side is
too stiff, and the other lateral side carries a stress: for the Holzapfel–Ogden defaults at λ 1.1,
19.50 instead of 19.06 kPa along the fibres and 5.57 instead of 2.09 kPa along the sheets; for a
`Compressible1` neo-Hookean, -1.5 kPa laterally against 3.0 along the axis.
**Why:** `uniaxial_tension` (and `equibiaxial`) prescribe equal, volume-preserving lateral
stretches. `p` can make one side traction-free; the other is free only if the material treats both
sides alike. An orthotropic wall with `use_heaviside=False` (the default: compressed fibres and
sheets resist) does not, and a compressible model has no `p` at all.
**Do instead:** let the lateral stretches differ and solve for them
([materials.md](materials.md) has the block); and decide, with the user, whether the fibres resist
compression.
<!-- verified: uniax_free.py (equal vs free sides, use_heaviside False and True); materials.py: Compressible1 T11 3.009, T22 -1.505 kPa; found by scenario run 1 -->

## A tension that does not fall with shortening empties the ventricle

**What happens:** the loop collapses: NaN within a beat for a sphere; in TriSeg one wall
collapses, the LV volume goes negative and `solve` fails, or the pressures become absurd (407/-69
mmHg at `dt` 0.25 ms).
**Why:** the active part of a sphere's pressure grows as it empties, and in TriSeg a shortening
wall pulls harder at the same stress. Only a tension that drops at once when the fibres shorten
holds the geometry.
**Do instead:** give a prescribed tension a length dependence (as the examples do); with a
contraction model in TriSeg pass its stiffness as `Ka` with `stretch_ref`
([electromechanics.md](electromechanics.md)). A smaller time step does not help.
<!-- verified: circ_lv_nolen.py: NaN; triseg_biv.py land-noKa: ValueError (negative V_LV) at 1 ms, LV 407/-69.2 mmHg and unequal stroke volumes at 0.25 ms (559 s) -->

## The valve flows chatter, and SV does not show it

**What happens:** a Land2017-driven sphere in Regazzoni2020 at `dt` 1 ms gives the same SV as at
0.5 ms (68.90 against 68.92 mL), but the aortic flow flips direction 77 times during ejection,
peaks at 1602 instead of 764 mL/s, and the LV peak pressure is 1.2 mmHg too high (5 mmHg at 2 ms).
**Why:** circulation's valves are explicit, and the contraction model's tension falls with the
shortening velocity; at 1 ms one step's outflow overshoots, the next step's tension drops, and the
flow oscillates. Linearising the tension with `Ka` does not remove it.
**Do instead:** use `dt` 0.5 ms for that coupling, and in the `dt/2` check compare the valve flows
and the tension step by step, not only SV and peak pressures (count the sign changes of
`numpy.diff(history["Q_AV"])` over a beat).
<!-- verified: chatter.py and land_ka.py (see electromechanics.md); found by scenario run 2 -->

## A contraction model inside circulation's pressure function advances wrongly

**What happens:** with `solve(method="RK45")` (or any scipy method) a stateful tension model in
`p_LV` sees trial points out of order and many evaluations per step.
**Why:** circulation's forward Euler calls the pressure function once per step, in order (and once
more at the start); adaptive methods do not.
**Do instead:** keep the default forward Euler at a fixed `dt`, advance the cell only when `t`
changes, and use `(t - t_prev) % beat` for the step (the time restarts each beat with
`num_beats`). Or write your own time loop, as `examples/ventricle/frank_starling.py` does.
<!-- verified: instrumented p_LV: 1601 calls for 2 beats at 1 ms, t = 0 twice then one per step, wrapping at 0.8 s; circulation's own skill measures about 8 times as many calls with RK45 -->

## sympy is slow in a loop

**What happens:** a script that substitutes numbers into the stress at every time step or root
iteration takes minutes.
**Why:** `subs` walks the expression each time (about 1.5 ms a point for Holzapfel–Ogden in
uniaxial tension).
**Do instead:** `sympy.lambdify` once and call the function (microseconds, and it takes arrays);
for a tight loop also compile it, as `examples/electro-mechanics/optimized.py` does with numba.
The ventricles already lambdify.
<!-- verified: materials.py: 20 points by subs 0.03 s, lambdify and evaluate 0.002 s -->

## The exact sphere refuses an anisotropic wall

**What happens:** `ThickSphere(Model(material=HolzapfelOgden()))` raises `ValueError`.
**Why:** the exact solution assumes the same stress in both directions of the wall plane; fibres
or an active stress along one direction break that.
**Do instead:** use an in-plane isotropic material for the sphere, or `ThickCylinder` with the
fibres along its axes (circumferential by default).
<!-- verified: basics.py: ValueError "The stress of the model is not the same in the two directions..." -->

## The examples reuse stale generated code

**What happens:** after editing an example's `.ode` file nothing changes.
**Why:** the electromechanics examples write the generated module (`ToRORd_dynCl_endo.py`, and
others) next to themselves and only regenerate it when it is missing.
**Do instead:** delete the generated `.py` files after changing an `.ode` file or gotranx.
<!-- verified: the `if not module_path.is_file()` guards in frank_starling.py, electro_mechanics.py and optimized.py; nh_torord_land_zeta_split.py's `rebuild = False` -->

## Installing or removing zero-mech 0.3.0 breaks the `gotranx` command

**What happens:** after `pip uninstall zero-mech` (or reinstalling it) `gotranx` is gone, although
gotranx is still installed.
**Why:** the 0.3.0 release declares a `gotranx` console script of its own, which pip then counts
as zero-mech's file.
**Do instead:** reinstall gotranx (`python -m pip install --force-reinstall --no-deps gotranx`);
fixed in the repository after 0.3.0 ([install.md](install.md)).
<!-- verified: see install.md -->
