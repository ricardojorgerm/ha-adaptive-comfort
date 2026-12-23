"""Enforce core dependency direction over the transitive in-package import graph.

Every import counts: module level, inside functions and under ``if TYPE_CHECKING:``.
"""

import ast
from pathlib import Path

import pytest

PACKAGE = "custom_components.adaptive_comfort.core"
CORE = Path(__file__).parents[1].joinpath(*PACKAGE.split("."))
MODULES = {path.stem: path for path in CORE.glob("*.py")}

# Every core module sits in exactly one layer; a new module must be placed here.
LAYERS = {
    # Pure estimation: physics, fits, evidence qualification, forecasts and scoring.
    "model": {
        "ambient",
        "cop",
        "delivery",
        "drift",
        "exchange",
        "learning",
        "linalg",
        "mixing",
        "model",
        "moisture",
        "park",
        "passive_fit",
        "persisted",
        "power",
        "presence",
        "predictor",
        "psychro",
        "rc_network",
        "response",
        "room_evidence",
        "rls",
        "series",
        "shutdown_fit",
        "source",
        "stats",
        "tail_decay",
        "thermal",
        "thermal_intervals",
    },
    # Decisions and advice built on the model.
    "planner": {
        "advice",
        "comfort",
        "controller",
        "cop_timing",
        "daily",
        "election",
        "fan_sharing",
        "house",
        "need",
        "night",
        "plan_seam",
        "planning",
        "regime",
        "shedding",
        "strategy",
        "tick_context",
        "tracker",
        "windows",
    },
    # Head command paths, signed depth and equipment guards.
    "actuator": {"direction", "head_depth", "heads", "plant"},
    # Read-only hardware assessment.
    "assessment": {name for name in MODULES if name.startswith("assessment")},
    "kernel": {"__init__", "numeric", "types"},
    "test_only": {"simulator"},
}
# Transitive reach each layer may never have.
FORBIDDEN = {
    "model": LAYERS["planner"] | LAYERS["assessment"],
    # head_depth's 0.5 K grid reaches assessment through response; it sends nothing.
    "assessment": LAYERS["planner"] | LAYERS["actuator"] - {"head_depth"},
}
# Edges that breach FORBIDDEN today, each with its reason. Remove an entry
# when its edge goes; test_known_edges_are_current fails until you do.
KNOWN_EDGES: dict[tuple[str, str], str] = {}
# Names assessment may neither import nor reference.
ACTUATOR_NAMES = {"controller", "planning", "plant", "Command", "Decision", "Settings", "tick"}


def _imports(tree):
    """Fully qualified imported names; relative imports resolve against core."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level <= 1, f"adapter import on line {node.lineno}"
            base = ".".join(filter(None, (PACKAGE if node.level else "", node.module)))
            yield base
            yield from (f"{base}.{alias.name}" for alias in node.names)


def _tree(stem):
    return ast.parse(MODULES[stem].read_text(), filename=str(MODULES[stem]))


def _edges(stem):
    prefix = f"{PACKAGE}."
    return {
        target
        for name in _imports(_tree(stem))
        if name.startswith(prefix)
        and (target := name.removeprefix(prefix).split(".")[0]) in MODULES
    }


GRAPH = {stem: _edges(stem) for stem in MODULES}


def _reach(stem, graph):
    seen, stack = set(), [stem]
    while stack:
        for target in graph[stack.pop()] - seen:
            seen.add(target)
            stack.append(target)
    return seen


def _path(source, target, graph):
    """One import chain source -> ... -> target, for a readable failure."""
    paths, frontier = {source: [source]}, [source]
    while frontier:
        node = frontier.pop(0)
        for nxt in sorted(graph[node] - paths.keys()):
            paths[nxt] = [*paths[node], nxt]
            frontier.append(nxt)
    return " -> ".join(paths[target])


def test_every_core_module_has_one_layer():
    placed = [stem for members in LAYERS.values() for stem in members]
    assert sorted(placed) == sorted(MODULES)


def test_known_edges_are_current():
    assert {edge for edge in KNOWN_EDGES if edge[1] in GRAPH[edge[0]]} == KNOWN_EDGES.keys()


@pytest.mark.parametrize("layer", sorted(FORBIDDEN))
def test_layer_never_reaches_forbidden_modules(layer):
    graph = {stem: GRAPH[stem] - {t for s, t in KNOWN_EDGES if s == stem} for stem in GRAPH}
    breaches = [
        _path(stem, target, graph)
        for stem in sorted(LAYERS[layer])
        for target in sorted(_reach(stem, graph) & FORBIDDEN[layer])
    ]
    assert not breaches


@pytest.mark.parametrize("module", sorted(MODULES), ids=str)
def test_core_direct_imports(module):
    tree = _tree(module)
    forbidden = {"homeassistant", "simulator"}
    if module in LAYERS["assessment"]:
        forbidden |= ACTUATOR_NAMES
        references = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        references.update(node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute))
        assert not references & ACTUATOR_NAMES
    for name in _imports(tree):
        assert not forbidden.intersection(name.split(".")), name
        assert not name.startswith("custom_components.") or name.startswith(PACKAGE), name


def test_only_the_tracker_sets_how_far_a_running_head_is_set():
    """One rule moves every running head; nothing else may write its setting."""
    writers = set()
    for stem in MODULES:
        for node in ast.walk(_tree(stem)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "set_depth":
                writers.add(stem)
            targets = node.targets if isinstance(node, ast.Assign) else []
            if any(isinstance(t, ast.Attribute) and t.attr == "setting" for t in targets):
                writers.add(stem)
    # head_depth holds the writer itself; types restores a stored setting.
    assert writers - {"head_depth", "types"} == {"tracker"}
