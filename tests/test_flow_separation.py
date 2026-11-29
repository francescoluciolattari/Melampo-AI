"""The diagnostic flow and the benches are apart (29 November 2026).

Until 29 November 2026 the reading of every report imported the gold set, and through it the linking bench and the
encoder bench, to know a text's language; two modules the flow uses (the prompts of the models' readings and the
confirmations of a second person) lived among the measures. Now ``melampo.evaluation`` holds only measures, and no
module the flow can reach imports one, not even inside a function. The follow-up between two exams
(``imaging.longitudinal``) is kept apart too: its constants cite no source until they are measured (RIDER, NLST).
"""

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
# where a diagnosis starts and where a person reviews it: the pipeline, the result, the reading of a report, the
# case folder and the archive of the confirmed cases, the interpreter of the images, the comparison of cases
FLOW = ("melampo.reasoning.clinical_pipeline", "melampo.reasoning.case_diagnosis", "melampo.data.report_reading",
        "melampo.data.case_review", "melampo.memory.case_base", "melampo.imaging.interpreter",
        "melampo.reasoning.case_analogy", "melampo.memory.case_anonymisation")
SCRIPTS = ("scripts/review_mask.py", "scripts/case_base.py")
APART = ("melampo.evaluation", "melampo.imaging.longitudinal")


def _file(name: str) -> Path | None:
    p = SRC.joinpath(*name.split("."))
    if (p / "__init__.py").exists():
        return p / "__init__.py"
    return p.with_suffix(".py") if p.with_suffix(".py").exists() else None


def _imports(tree: ast.AST, package: str) -> set[str]:
    """Every module of melampo a file imports, at the top or inside a function."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1] + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            names = [base] + [f"{base}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        else:
            continue
        out |= {n for n in names if n.startswith("melampo") and _file(n)}
    return out


def _reach(starts: set[str]) -> dict[str, str]:
    """The modules reachable from ``starts``, each with the module that first imports it. The package ``melampo``
    itself is not followed: its only imports are the lazy entry of the prototype runtime."""
    seen: dict[str, str] = {s: "" for s in starts}
    todo = list(starts)
    while todo:
        name = todo.pop()
        f = _file(name)
        if f is None:
            continue
        package = name if f.name == "__init__.py" else name.rsplit(".", 1)[0]
        parents = {".".join(name.split(".")[:i]) for i in range(2, len(name.split(".")))}
        for found in _imports(ast.parse(f.read_text(encoding="utf-8")), package) | parents:
            if found not in seen:
                seen[found] = name
                todo.append(found)
    return seen


def _flow() -> dict[str, str]:
    starts = set(FLOW)
    for script in SCRIPTS:
        starts |= _imports(ast.parse((ROOT / script).read_text(encoding="utf-8")), "")
    return _reach(starts)


def test_no_module_the_flow_reaches_is_a_measure():
    reached = _flow()
    assert len(reached) > 100                     # the closure is the flow, not an empty walk
    apart = {m: by for m, by in reached.items() if m.startswith(APART)}
    assert apart == {}, f"the flow reaches modules kept apart (module: imported by): {apart}"


def test_the_measures_are_all_in_evaluation_and_none_is_imported_by_the_program():
    program = [p for p in (SRC / "melampo").rglob("*.py") if "evaluation" not in p.relative_to(SRC).parts]
    importers = {}
    for p in program:
        rel = p.relative_to(SRC).with_suffix("")
        name = ".".join(rel.parts[:-1] if rel.name == "__init__" else rel.parts)
        package = name if p.name == "__init__.py" else name.rsplit(".", 1)[0]
        used = {m for m in _imports(ast.parse(p.read_text(encoding="utf-8")), package)
                if m.startswith("melampo.evaluation")}
        if used:
            importers[name] = sorted(used)
    # the October path's connector of published case reports feeds its benchmark: it is part of that measure
    assert set(importers) <= {"melampo.connectors.pmc_case_reports", "melampo.app"}, importers
    assert not _flow().keys() & {"melampo.connectors.pmc_case_reports", "melampo.app"}


def test_importing_the_flow_loads_no_measure():
    code = (f"import sys; sys.path.insert(0, {str(SRC)!r})\n" +
            "".join(f"import {m}\n" for m in FLOW) +
            "print(sorted(m for m in sys.modules if m.startswith(('melampo.evaluation', 'melampo.imaging.longitudinal'))))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]", done.stdout
