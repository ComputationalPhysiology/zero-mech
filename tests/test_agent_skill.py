"""The agent skill in plugins/zero-mech: manifests, portability, and that everything the skill
names exists (zero_mech objects, their keyword arguments, argument values, methods and
attributes, parameter and symbol names, example files and `.ode` components), and that the
reference numbers the skill quotes are what zero_mech computes. Names in other packages
(crossbridge, circulation, fenicsx-pulse, gotranx's own API) are not checked."""

from __future__ import annotations

import ast
import dataclasses
import functools
import importlib
import inspect
import json
import re
import textwrap
import typing
import warnings
from pathlib import Path
from typing import Any

import pytest
import sympy as sp

import zero_mech
from zero_mech import active, compressibility, experiments, material, thick_wall, ventricle

ROOT = Path(__file__).resolve().parents[1]
REPO = "zero-mech"
OWNER = "ComputationalPhysiology"
SKILL_NAME = "zero-mech-simulation"
IMPORT_NAME = "zero_mech"
FORBIDDEN_TOOL_NAMES = (
    "AskUserQuestion",
    "TodoWrite",
    "Skill tool",
    "Agent tool",
    "subagent_type",
    "Bash tool",
    "Read tool",
)
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
MODULES = (zero_mech, active, compressibility, experiments, material, thick_wall, ventricle)
# Heads of dotted names in code: the package and its modules as the skill writes them, and the
# classes it exports (`SphericalVentricle.from_radius`).
SNIPPET_NAMESPACE: dict[str, Any] = {
    "zero_mech": zero_mech,
    "active": active,
    "compressibility": compressibility,
    "experiments": experiments,
    "material": material,
    "thick_wall": thick_wall,
    **{name: getattr(zero_mech, name) for name in zero_mech.__all__ if name[0].isupper()},
}
# Names the skill uses for an instance without always showing where it comes from.
CONVENTIONAL_INSTANCES: dict[str, type] = {
    "model": zero_mech.Model,
    "experiment": experiments.MechanicalExperiment,
    "lv": zero_mech.SphericalVentricle,
    "triseg": zero_mech.TriSeg,
    "state": ventricle.TriSegState,
    "exact": zero_mech.ThickSphere,
}
# Functions the skill writes without their module (`simple_shear(plane="fs")`).
BARE_FUNCTIONS = ("uniaxial_tension", "equibiaxial", "simple_shear", "full_matrix")
# Quoted names that belong to fenicsx-pulse (ActiveStress formulations).
PULSE_NAMES = {"invariant", "stretch"}
# Names from other packages, or from the cell model's `.ode` file, that the skill writes as
# inline code and that do not appear in this repository's examples.
EXTERNAL_NAMES = {
    # circulation
    "Regazzoni2020",
    # crossbridge and other contraction models
    "SL_ref",
}


def _marketplace() -> dict:
    return json.loads(MARKETPLACE.read_text(encoding="utf-8"))


def _plugin_dir() -> Path:
    (entry,) = _marketplace()["plugins"]
    return (ROOT / entry["source"]).resolve()


def _skill_dir() -> Path:
    return _plugin_dir() / "skills" / SKILL_NAME


def _skill_files() -> list[Path]:
    return sorted(_skill_dir().glob("*.md"))


def _skill_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in _skill_files())


def _python_blocks(text: str) -> list[str]:
    return [textwrap.dedent(b) for b in re.findall(r"```python\n(.*?)```", text, flags=re.S)]


def _prose(text: str) -> str:
    return re.sub(r"```.*?```", "", re.sub(r"<!--.*?-->", "", text, flags=re.S), flags=re.S)


def _inline_code(text: str) -> list[str]:
    # Inline code may wrap onto the next line in the Markdown source.
    return [" ".join(s.split()) for s in re.findall(r"`([^`]+)`", _prose(text))]


def _code_spans(text: str) -> list[str]:
    """Fenced code blocks and inline code: where the skill names API, commands and paths."""
    return re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S) + _inline_code(text)


def _frontmatter(text: str) -> dict[str, str]:
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    block = text.split("---\n", 2)[1]
    out = {}
    for line in block.splitlines():
        if line.strip():
            key, _, value = line.partition(":")
            out[key.strip()] = value.strip()
    return out


def _examples_text() -> str:
    return "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted((ROOT / "examples").rglob("*"))
        if p.suffix in (".py", ".ode") and "generated" not in p.parts  # code the examples write
    )


# --- Manifests and portability ---------------------------------------------------------------


def test_skill_uses_this_checkout():
    """The names below are checked against the zero_mech this file sits next to. With a
    non-editable install or another worktree's editable install, they are checked against that
    copy instead, so say so rather than fail."""
    if Path(zero_mech.__file__).resolve().parent != ROOT / "src" / IMPORT_NAME:
        pytest.skip(f"{IMPORT_NAME} is imported from {zero_mech.__file__}, not this checkout")


def test_marketplace_manifest():
    data = _marketplace()
    assert data["name"] == REPO
    assert data["owner"]["name"]
    (entry,) = data["plugins"]
    assert entry["name"] == REPO
    assert entry["source"] == f"./plugins/{REPO}"
    assert (_plugin_dir() / ".claude-plugin" / "plugin.json").is_file()


def test_plugin_manifest_has_no_version():
    """Without a version, plugin installs follow the repository's commits; a version would hold
    users on it until someone remembers to change it at release."""
    plugin = json.loads(
        (_plugin_dir() / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
    )
    assert plugin["name"] == REPO
    assert "version" not in plugin
    (entry,) = _marketplace()["plugins"]
    assert "version" not in entry


def test_skill_frontmatter_is_portable_and_small():
    text = (_skill_dir() / "SKILL.md").read_text(encoding="utf-8")
    meta = _frontmatter(text)
    assert set(meta) <= {"name", "description", "license", "metadata"}, set(meta)
    assert meta["name"] == SKILL_NAME
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", meta["name"]) and len(meta["name"]) <= 64
    assert 0 < len(meta["description"]) <= 1024
    assert len(text.splitlines()) < 500
    assert (_skill_dir() / "gotchas.md").is_file()


def test_skill_portable_wording():
    """No agent-specific tool names, and no slash commands, in the skill's instructions."""
    text = _skill_text()
    hits = [name for name in FORBIDDEN_TOOL_NAMES if name in text]
    hits += re.findall(r"(?<![\w/.:-])/(?:plugin|skills?|mcp|agents)\b", _prose(text))
    assert not hits, f"agent-specific names in the skill: {hits}"


def test_skill_relative_links_resolve():
    for path in _skill_files():
        prose = _prose(path.read_text(encoding="utf-8"))
        for target in re.findall(r"\]\(([^)\s#]+)(?:#[^)]*)?\)", prose):
            if re.match(r"[a-z]+:", target):
                continue
            assert (path.parent / target).exists(), f"{path.name}: broken link {target}"


def test_skill_repo_links_exist():
    """Every link to a file in this repository on GitHub points to a file that exists."""
    pattern = rf"github\.com/{OWNER}/{REPO}/(?:blob|tree)/main/([^)\s>#`]+)"
    paths = set(re.findall(pattern, _skill_text()))
    missing = sorted(p for p in paths if not (ROOT / p.rstrip("/")).exists())
    assert not missing, f"links to files that do not exist: {missing}"


def test_skill_repo_paths_exist():
    """Every backticked path into this repository (`examples/...`, `docs/...`, `tests/...`,
    `src/zero_mech/...`) exists, and every bare example file name (`optimized.py`,
    `torord_land.glue.ode`) is a file under `examples/`."""
    paths, files = set(), set()
    for span in _code_spans(_skill_text()):
        paths |= set(re.findall(r"(?<![\w/.-])((?:examples|docs|tests|src)/[\w./-]*\w)", span))
        files |= set(re.findall(r"(?<![\w/.-])([A-Za-z]\w*\.(?:py|ode))\b(?!/)", span))
    assert paths and files, "the skill should name the package's examples"
    missing = sorted(p for p in paths if not (ROOT / p).exists())
    names = {p.name for p in (ROOT / "examples").rglob("*")}
    missing += sorted(f for f in files if f not in names)
    assert not missing, f"files that do not exist: {missing}"


# --- What the package defines ----------------------------------------------------------------


def _public_classes() -> list[type]:
    out = {}
    for module in MODULES:
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__.startswith(IMPORT_NAME):
                out[obj.__qualname__] = obj
    return list(out.values())


def _instance_attributes(cls: type) -> set[str]:
    """Attributes any method of the class (or a base class) assigns (`self.x = ...`), and its
    dataclass fields."""
    names: set[str] = set()
    for klass in inspect.getmro(cls):
        if klass is object:
            continue
        if dataclasses.is_dataclass(klass):
            names |= {f.name for f in dataclasses.fields(klass)}
        try:
            source = inspect.getsource(klass)
        except (TypeError, OSError):
            continue
        names |= set(re.findall(r"self\.(\w+)\s*(?:\[[^\]]*\])?\s*(?::|=(?!=))", source))
    return names


def _has_attribute(cls: type, name: str) -> bool:
    return hasattr(cls, name) or name in _instance_attributes(cls)


@functools.lru_cache(maxsize=None)
def _parameter_names() -> frozenset[str]:
    """Every parameter of the parts of a model, by name (`mu`, `a_f`, `κ`, `p`, `Ta`)."""
    names: set[str] = set()
    for cls in _public_classes():
        part = issubclass(cls, zero_mech.atoms.AbstractStrainEnergy)
        if not part or inspect.isabstract(cls) or cls.__name__.startswith("_"):
            continue
        obj = cls()
        names |= set(obj.variables()) | {str(k) for k in obj.default_parameters()}
    return frozenset(names)


@functools.lru_cache(maxsize=None)
def _symbol_names() -> frozenset[str]:
    """Every symbol an `Atom` can be indexed by: parameters, experiments' and ventricles'
    symbols."""
    names = set(_parameter_names())
    for exp in (
        experiments.uniaxial_tension(),
        experiments.equibiaxial(),
        experiments.simple_shear(),
        experiments.full_matrix(),
    ):
        names |= set(exp.variables())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for obj in (
            zero_mech.SphericalVentricle(V0=1.0, Vw=1.0),
            zero_mech.TriSeg(),
            zero_mech.ThickSphere(),
        ):
            names |= set(obj.variables())
    return frozenset(names)


def _resolve(dotted: str) -> Any:
    head, *rest = dotted.split(".")
    obj: Any = SNIPPET_NAMESPACE[head]
    for attr in rest:
        try:
            obj = getattr(obj, attr)
        except AttributeError:
            if not inspect.ismodule(obj):
                raise
            obj = importlib.import_module(f"{obj.__name__}.{attr}")
    return obj


def _resolves_on_a_class_of(dotted: str) -> bool:
    """`material.default_parameters`: a method of the classes of a module, called on an instance
    the prose names after the module."""
    head, *rest = dotted.split(".")
    module = SNIPPET_NAMESPACE.get(head)
    if not inspect.ismodule(module) or len(rest) != 1:
        return False
    return any(
        hasattr(cls, rest[0])
        for _, cls in inspect.getmembers(module, inspect.isclass)
        if cls.__module__ == module.__name__
    )


def test_skill_package_names_resolve():
    """Every dotted name the skill writes in code (`zero_mech.material.HolzapfelOgden`,
    `experiments.uniaxial_tension`, `SphericalVentricle.from_radius`, ...) exists."""
    heads = "|".join(sorted(SNIPPET_NAMESPACE, key=len, reverse=True))
    pattern = rf"(?<![\w/.-])((?:{heads})(?:\.[A-Za-z_]\w*)+)"
    names = {n for span in _code_spans(_skill_text()) for n in re.findall(pattern, span)}
    names = {n for n in names if not re.search(r"\.(py|ode|md|toml)$", n)}
    assert names, f"the skill should name {IMPORT_NAME} objects"
    bad = []
    for name in sorted(names):
        try:
            _resolve(name)
        except (ImportError, AttributeError):
            if not _resolves_on_a_class_of(name):
                bad.append(name)
    assert not bad, f"unknown {IMPORT_NAME} names: {bad}"


# --- The skill's Python ----------------------------------------------------------------------


def _snippets() -> list[tuple[str, list[ast.Module]]]:
    """The skill's Python: the fenced blocks of each file, checked in order as one script (a
    block uses what the file's earlier blocks defined), and every inline span that parses as
    Python and calls or indexes something, on its own."""
    out = []
    for path in _skill_files():
        text = path.read_text(encoding="utf-8")
        blocks = _python_blocks(text)
        if blocks:  # a block that does not parse fails here
            out.append((f"{path.name} blocks", [ast.parse(b) for b in blocks]))
    for span in _inline_code(_skill_text()):
        if not re.search(r"[(\[]", span) and not span.startswith(("from ", "import ")):
            continue
        try:
            tree = ast.parse(span)
        except SyntaxError:
            continue
        kinds = (ast.Call, ast.ImportFrom, ast.Import, ast.Subscript)
        if any(isinstance(n, kinds) for n in ast.walk(tree)):
            out.append((span, [tree]))
    return out


class _Instance:
    def __init__(self, cls: type) -> None:
        self.cls = cls


def _return_class(target: Any) -> type | None:
    """The class a zero_mech function or method returns, from its annotation."""
    func = target.__func__ if inspect.ismethod(target) else target
    try:
        hints = typing.get_type_hints(func)
    except Exception:
        return None
    ret = hints.get("return")
    return ret if inspect.isclass(ret) and ret.__module__.startswith(IMPORT_NAME) else None


class _Checker(ast.NodeVisitor):
    """Track what names refer to (imports, zero_mech classes and instances, dict literals), and
    check calls against signatures (keywords, `Literal` argument values, `parameters=` keys),
    attributes read from instances, and the keys instances are indexed by."""

    def __init__(self) -> None:
        # The package's names as the prose writes them, bare functions of experiments included
        self.env: dict[str, Any] = dict(SNIPPET_NAMESPACE)
        self.env.update({n: getattr(experiments, n) for n in BARE_FUNCTIONS})
        self.env.update({k: _Instance(v) for k, v in CONVENTIONAL_INSTANCES.items()})
        self.problems: list[str] = []
        self.calls = 0
        self.dicts: dict[str, ast.Dict] = {}

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and node.module.split(".")[0] == IMPORT_NAME:
            module = importlib.import_module(node.module)
            for alias in node.names:
                try:
                    self.env[alias.asname or alias.name] = getattr(module, alias.name)
                except AttributeError:
                    self.problems.append(f"from {node.module} import {alias.name}: no such name")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] == IMPORT_NAME:
                self.env[alias.asname or IMPORT_NAME] = importlib.import_module(IMPORT_NAME)

    def visit_For(self, node: ast.For) -> None:
        for target in ast.walk(node.target):
            if isinstance(target, ast.Name):
                self.env.pop(target.id, None)
                self.dicts.pop(target.id, None)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if isinstance(node.value, ast.Dict):
            for name in names:
                self.dicts[name] = node.value
                self.env.pop(name, None)
            return
        value = self._value(node.value)
        for name in names:
            self.dicts.pop(name, None)
            if value is None:
                self.env.pop(name, None)
            else:
                self.env[name] = value

    def _value(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Call):
            target = self._lookup(node.func)
            if inspect.isclass(target):
                return _Instance(target)
            if callable(target) and not isinstance(target, _Instance):
                cls = _return_class(target)
                return _Instance(cls) if cls is not None else None
            return None
        return self._lookup(node)

    def _lookup(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Name):
            return self.env.get(node.id)
        if isinstance(node, ast.Attribute):
            base_obj = self._lookup(node.value)
            if base_obj is None:
                return None
            cls = base_obj.cls if isinstance(base_obj, _Instance) else base_obj
            module = str(getattr(cls, "__module__", None) or getattr(cls, "__name__", ""))
            if not module.startswith(IMPORT_NAME):
                return None
            try:
                return getattr(cls, node.attr)
            except AttributeError:
                if inspect.ismodule(cls):
                    try:
                        return importlib.import_module(f"{cls.__name__}.{node.attr}")
                    except ImportError:
                        pass
                dotted = ast.unparse(node)
                if not isinstance(base_obj, _Instance) and not _resolves_on_a_class_of(dotted):
                    self.problems.append(f"{dotted}: no attribute {node.attr}")
                return None
        return None

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.generic_visit(node)
        base_obj = self._lookup(node.value)
        if isinstance(base_obj, _Instance) and not _has_attribute(base_obj.cls, node.attr):
            self.problems.append(f"{ast.unparse(node)}: {base_obj.cls.__name__} has no {node.attr}")

    def visit_Subscript(self, node: ast.Subscript) -> None:
        """`experiment["λ"]`, `model["p"]`: a symbol the instance has."""
        self.generic_visit(node)
        owner = self._lookup(node.value)
        key = node.slice
        if (
            isinstance(owner, _Instance)
            and issubclass(owner.cls, zero_mech.atoms.Atom)
            and isinstance(key, ast.Constant)
            and isinstance(key.value, str)
            and key.value not in _symbol_names()
        ):
            self.problems.append(f"{ast.unparse(node)}: no symbol {key.value!r}")

    def _check_parameters(self, call: str, value: ast.AST) -> None:
        literal = self.dicts.get(value.id) if isinstance(value, ast.Name) else value
        if isinstance(literal, ast.Dict):
            for key in literal.keys:
                if isinstance(key, ast.Constant) and key.value not in _parameter_names():
                    self.problems.append(f"{call}: no model parameter {key.value!r}")

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        target = self._lookup(node.func)
        if target is None or isinstance(target, _Instance) or not callable(target):
            return
        if not getattr(target, "__module__", "").startswith(IMPORT_NAME):
            return
        self.calls += 1
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            return
        params = signature.parameters
        takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
        call = ast.unparse(node)
        names = [n for n in params if n != "self"]
        given = list(zip(names, node.args)) + [(kw.arg, kw.value) for kw in node.keywords]
        for name, value in given:
            if name is None:
                continue
            if name not in params and not takes_any:
                self.problems.append(f"{call}: no keyword argument {name!r}")
                continue
            if name == "parameters":
                self._check_parameters(call, value)
            hint = typing.get_type_hints(target).get(name) if not inspect.isclass(target) else None
            if typing.get_origin(hint) is typing.Literal and isinstance(value, ast.Constant):
                if value.value not in typing.get_args(hint):
                    self.problems.append(f"{call}: {name} cannot be {value.value!r}")


def test_skill_python_uses_existing_api():
    """Every import, attribute, method, keyword argument, `Literal` argument value, parameter
    name and symbol key the skill's Python uses exists."""
    problems = []
    calls = 0
    for source, trees in _snippets():
        checker = _Checker()
        for tree in trees:
            checker.visit(tree)
        problems += [f"{p}  [in: {source.strip().splitlines()[0][:60]}]" for p in checker.problems]
        calls += checker.calls
    assert calls, f"the skill should show calls into {IMPORT_NAME}"
    assert not problems, "\n".join(problems)


def _known_names() -> set[str]:
    """Parameters, symbols, keyword arguments, attributes and module-level names of zero_mech."""
    names = set(_symbol_names())
    for module in MODULES:
        names |= set(dir(module))
    for cls in _public_classes():
        names |= set(dir(cls)) | _instance_attributes(cls)
        members: list[Any] = [cls, *(m for _, m in inspect.getmembers(cls, callable))]
        for member in members:
            try:
                names |= set(inspect.signature(member).parameters)
            except (TypeError, ValueError):
                pass
    for module in MODULES:
        for _, func in inspect.getmembers(module, inspect.isfunction):
            names |= set(inspect.signature(func).parameters)
            for hint in typing.get_type_hints(func).values():  # simple_shear's planes
                if typing.get_origin(hint) is typing.Literal:
                    names |= {str(v) for v in typing.get_args(hint)}
    return names


def _names_bound_in_blocks() -> set[str]:
    """Variables, functions and classes the skill's own Python blocks define (`lam2`)."""
    names: set[str] = set()
    for block in _python_blocks(_skill_text()):
        for node in ast.walk(ast.parse(block)):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
    return names


def test_skill_prose_names_exist():
    """Every identifier-like name the skill writes as inline code with an underscore or a digit
    (`a_f`, `V0`, `stretch_ref`, `pressure_expr`, `p_LV`, `dLambda`) is a zero_mech parameter,
    symbol, keyword argument or attribute, appears in the package's examples, or is a known name
    of another package, or is defined in one of the skill's blocks. Quoted names (`"fs"`,
    `"invariant"`, `"zeta"`) likewise, or appear quoted in the examples."""
    allowed = _known_names() | EXTERNAL_NAMES | _names_bound_in_blocks()
    examples = _examples_text()
    spans = _inline_code(_skill_text())
    bare = {s for s in spans if re.fullmatch(r"[A-Za-z]\w*", s) and re.search(r"[_\d]", s)}
    quoted = {m for s in spans for m in re.findall(r"^\"(\w+)\"$", s)}
    missing = sorted(n for n in bare if n not in allowed and not re.search(rf"\b{n}\b", examples))
    missing += sorted(
        f'"{n}"' for n in quoted if n not in allowed | PULSE_NAMES and f'"{n}"' not in examples
    )
    assert bare and quoted, "the skill should name parameters and argument values"
    assert not missing, f"unknown names: {missing}"
    unused = sorted(n for n in EXTERNAL_NAMES if n not in bare and n not in "\n".join(spans))
    assert not unused, f"no longer used by the skill, remove from EXTERNAL_NAMES: {unused}"


def test_skill_composed_model_claims():
    """The examples' composed ToR-ORd-Land model has the state and parameter counts, the
    coupling parameters and the split table electromechanics.md gives. (Composing takes a few
    seconds; skips without gotranx and odezoo, which are in the `examples` extra, or offline.)"""
    pytest.importorskip("gotranx")
    odezoo = pytest.importorskip("odezoo")
    import sys

    sys.path.insert(0, str(ROOT / "examples" / "electro-mechanics"))
    import compose_torord_land

    text = _prose((_skill_dir() / "electromechanics.md").read_text(encoding="utf-8"))
    try:
        ode = compose_torord_land.load()
    except odezoo.FetchError as e:  # pragma: no cover
        pytest.skip(f"odezoo could not fetch the models: {e}")
    assert f"{ode.num_states} states, {ode.num_parameters} parameters" in text
    names = {p.name for p in ode.parameters}
    assert {"lmbda", "dLambda", "Tref"} <= names
    for split, signature in compose_torord_land.SPLITS.items():
        mechanics = ode.split("mechanics", **signature).get_component("mechanics")
        row = next(line for line in text.splitlines() if line.strip().startswith(f'| `"{split}"`'))
        needs = set(mechanics.to_ode().missing_variables)
        states = {s.name for s in mechanics.states}
        for name in needs | states | (set(signature["outputs"]) - states):
            assert f"`{name}`" in row, f"{split}: {name} not in {row}"


# --- Reference numbers -----------------------------------------------------------------------


def _says(filename: str, number: str) -> None:
    """The number is in the file's prose or code, not only in a `verified` comment (which
    quotes more digits, `1.1935` for `1.193`, and would hide a changed number)."""
    text = re.sub(
        r"<!--.*?-->", "", (_skill_dir() / filename).read_text(encoding="utf-8"), flags=re.S
    )
    assert number in text, f"{filename} should quote {number}"


KPA_TO_MMHG = 7.50062
SOFT = {"a": 0.3, "b": 5.0, "a_f": 1.0, "b_f": 4.0, "a_s": 0.0, "a_fs": 0.0}


def test_skill_reference_numbers():
    """The cheap numbers the skill quotes, recomputed: so that a change in the package that
    moves them fails here instead of leaving the skill wrong."""
    ho = zero_mech.Model(material=material.HolzapfelOgden())
    stiff = zero_mech.SphericalVentricle(ho, V0=50.0, Vw=150.0)
    soft = zero_mech.SphericalVentricle(ho, V0=50.0, Vw=150.0, parameters=SOFT)
    _says("materials.md", f"{float(stiff.pressure(120.0)) * KPA_TO_MMHG:.0f} mmHg at 120 mL")
    _says("gotchas.md", f"{float(soft.pressure(120.0)) * KPA_TO_MMHG:.0f} mmHg at 120 mL")
    _says("SKILL.md", f"{float(soft.pressure(120.0, Ta=60.0)) * KPA_TO_MMHG:.1f} mmHg")
    _says("ventricles.md", f"{float(soft.stretch(120.0)):.3f}")

    state = zero_mech.TriSeg(ho, parameters=SOFT).solve(120.0, 130.0)
    _says(
        "ventricles.md", f"{state.p_LV * KPA_TO_MMHG:.1f} and {state.p_RV * KPA_TO_MMHG:.1f} mmHg"
    )

    exact = zero_mech.ThickSphere(Ri=1.0, Ro=1.2)
    one_fibre = zero_mech.SphericalVentricle.from_radius(1.0, 0.2)
    V = 2.0 * exact.V0
    _says("ventricles.md", f"{float(exact.pressure(V)):.2f} and {float(one_fibre.pressure(V)):.2f}")

    scipy_optimize = pytest.importorskip("scipy.optimize")
    lam, lam2 = sp.symbols("lam lam2", positive=True)
    F = sp.diag(lam, lam2, 1 / (lam * lam2))
    quoted = {"NeoHookean": "4.51 kPa", "HolzapfelOgden": "19.06 kPa"}
    for mat in (material.NeoHookean(), material.HolzapfelOgden()):
        model = zero_mech.Model(material=mat)
        T = model.cauchy_stress(F).subs(mat.default_parameters())
        p_free = sp.solve(T[1, 1], model["p"])[0]
        side = sp.lambdify((lam, lam2), T[2, 2].subs(model["p"], p_free))
        axial = sp.lambdify((lam, lam2), T[0, 0].subs(model["p"], p_free))
        lam2_free = scipy_optimize.brentq(lambda x: side(1.1, x), 0.5, 1.5)
        value = f"{axial(1.1, lam2_free):.2f} kPa"
        assert value == quoted[type(mat).__name__], value
        _says("materials.md", value)


def test_skill_free_fibre_numbers():
    """The free contraction of a neo-Hookean fibre under the two active-stress conventions."""
    scipy_optimize = pytest.importorskip("scipy.optimize")
    exp = experiments.uniaxial_tension()
    lam = exp["λ"]
    for act in (zero_mech.ActiveStress(), zero_mech.StretchActiveStress()):
        model = zero_mech.Model(material=material.NeoHookean(), active=act)
        P = model.first_piola_kirchhoff(exp.F)
        p_free = sp.solve(P[1, 1], model["p"])[0]
        P11 = sp.lambdify((lam, model["Ta"], model["mu"]), P[0, 0].subs(model["p"], p_free))
        stretch = scipy_optimize.brentq(lambda x: P11(x, 10.0, 15.0), 0.5, 1.0)
        _says(
            "materials.md",
            f"λ = {stretch:.3f}" if isinstance(act, zero_mech.ActiveStress) else f"{stretch:.3f}",
        )
