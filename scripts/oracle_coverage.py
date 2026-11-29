"""Report which of interpret's prediction-time input rules our comparisons reach.

    EBM_ORACLE_COVERAGE=.oracle.cov pytest python/tests
    python scripts/oracle_coverage.py .oracle.cov [--details] [--fail-under PCT]

The scope is every function a prediction can reach: starting from interpret's
prediction entry points, follow calls by name through the modules that clean,
convert and bin inputs. That scope is found from interpret's source, so it
follows interpret's code when a new release changes it. For each function, it
shows which lines and branches no prediction in our tests ran; each of those is
a rule of interpret's that ebm-rs is never compared against.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import sys
from dataclasses import dataclass, field
from pathlib import Path

import coverage

MODULES = [
    "interpret.utils._clean_x",
    "interpret.utils._clean_simple",
    "interpret.glassbox._ebm._bin",
]
ENTRY_POINTS = ["preclean_X", "clean_X_and_init_score", "eval_terms", "ebm_predict_scores"]
# Reachable functions that don't apply to ebm-rs, and why. They are still listed,
# but left out of the percentage.
NOT_RELEVANT = {
    "clean_X_and_init_score": "init_score (starting from another model's scores) isn't supported",
    "clean_dimensions": "only cleans init_score",
    "_remove_extra_dimensions": "only cleans init_score",
    "_process_sparse_column_schematized_without_pandas": "interpret's path without pandas",
}


@dataclass
class Function:
    name: str
    path: str
    start: int
    end: int
    calls: set[str] = field(default_factory=set)


def functions() -> dict[str, Function]:
    """Top-level functions of MODULES, with the names each one calls."""
    found: dict[str, Function] = {}
    for mod in MODULES:
        path = importlib.import_module(mod).__file__
        assert path is not None
        tree = ast.parse(Path(path).read_text())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                f = Function(node.name, path, node.lineno, node.end_lineno or node.lineno)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        fn = sub.func
                        if isinstance(fn, ast.Name):
                            f.calls.add(fn.id)
                        elif isinstance(fn, ast.Attribute):
                            f.calls.add(fn.attr)
                    elif isinstance(sub, ast.Name):
                        f.calls.add(sub.id)  # functions passed as values
                found[node.name] = f
    return found


def reachable(funcs: dict[str, Function]) -> list[Function]:
    seen: set[str] = set()
    todo = [e for e in ENTRY_POINTS if e in funcs]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        todo += [c for c in funcs[name].calls if c in funcs and c not in seen]
    return sorted((funcs[n] for n in seen), key=lambda f: (f.path, f.start))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_file")
    ap.add_argument("--details", action="store_true", help="print each unrun line")
    ap.add_argument("--fail-under", type=float, default=None)
    args = ap.parse_args()

    cov = coverage.Coverage(data_file=args.data_file)
    cov.load()
    scope = reachable(functions())

    by_file: dict[str, tuple[set[int], set[int], list[tuple[int, int]]]] = {}
    for path in {f.path for f in scope}:
        # The public API has no branch detail per line range.
        analysis = cov._analyze(path)
        missing_arcs = [
            (a, b) for a, targets in analysis.missing_branch_arcs().items() for b in targets
        ]
        by_file[path] = (set(analysis.statements), set(analysis.missing), missing_arcs)

    total = run = branch_missed = 0
    relevant_total = relevant_run = 0
    print(f"{'function':64} {'lines run':>12} {'branches never taken':>21}")
    for f in scope:
        statements, missing, arcs = by_file[f.path]
        own = {n for n in statements if f.start <= n <= f.end}
        miss = {n for n in missing if f.start <= n <= f.end}
        own_arcs = [(a, b) for a, b in arcs if f.start <= a <= f.end]
        total += len(own)
        run += len(own) - len(miss)
        branch_missed += len(own_arcs)
        if f.name not in NOT_RELEVANT:
            relevant_total += len(own)
            relevant_run += len(own) - len(miss)
        name = f.path.split("interpret/")[-1] + ":" + f.name
        note = f"  (not relevant: {NOT_RELEVANT[f.name]})" if f.name in NOT_RELEVANT else ""
        print(f"{name:64} {len(own) - len(miss):>5}/{len(own):<6} {len(own_arcs):>21}{note}")
        if args.details and (miss or own_arcs):
            src = Path(f.path).read_text().splitlines()
            for n in sorted(miss):
                print(f"      line {n:5} never run: {src[n - 1].strip()[:90]}")
            for a, b in own_arcs:
                where = f"to line {b}" if b > 0 else "to the function's exit"
                print(f"      line {a:5} never went {where}: {src[a - 1].strip()[:70]}")
    pct = 100.0 * relevant_run / relevant_total if relevant_total else 100.0
    print(
        f"\n{len(scope)} functions reachable from prediction; lines run: {run}/{total}, "
        f"branches never taken: {branch_missed}\n"
        f"relevant to ebm-rs: {relevant_run}/{relevant_total} lines run ({pct:.1f}%)"
    )
    if args.fail_under is not None and pct < args.fail_under:
        print(f"FAIL: below {args.fail_under}%")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
