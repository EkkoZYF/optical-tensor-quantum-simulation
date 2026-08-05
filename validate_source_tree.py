"""Validate the release source tree without importing heavy dependencies.

This check parses every Python source file and verifies that task-local imports
resolve to files in the same task directory.  It intentionally does not import
PyTorch or allocate an optical propagation grid.
"""

from __future__ import annotations

import ast
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent

EXPECTED_FILES = {
    "deutsch": {
        "Deutsch_algorithm_POTMM_8w.py",
        "POTMM_8.py",
        "Readout_results.py",
        "Rayleigh_Sommerfeld_Diffraction.py",
        "plot_deutsch_results.py",
    },
    "grover_mps": {
        "POTMM_8_flexible.py",
        "POTMM_configurable.py",
        "Readout_results_bond2.py",
        "Grover_POTMM_bond2_configurable.py",
        "Grover_POTMM_all_targets_capture.py",
        "evaluate_grover_all_targets.py",
        "plot_iteration9_all_targets.py",
        "Grover_POTMM_size_scaling.py",
        "test_dense_mps_bond_scaling.py",
        "test_brickwork_mps_scaling.py",
        "plot_two_benchmark_figures.py",
        "plot_iteration9_all_targets_with_size.py",
        "plot_grover_processed_results.py",
    },
}


def imported_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def main() -> int:
    errors: list[str] = []

    for directory_name, expected_names in EXPECTED_FILES.items():
        directory = ROOT / directory_name
        if not directory.is_dir():
            errors.append(f"Missing directory: {directory_name}")
            continue

        present_names = {path.name for path in directory.iterdir() if path.is_file()}
        for missing in sorted(expected_names - present_names):
            errors.append(f"Missing file: {directory_name}/{missing}")

        local_modules = {path.stem for path in directory.glob("*.py")}
        for path in sorted(directory.glob("*.py")):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            except SyntaxError as error:
                errors.append(f"Syntax error in {path.relative_to(ROOT)}: {error}")
                continue

            for module in imported_modules(tree):
                if module in {
                    "POTMM_8",
                    "POTMM_8_flexible",
                    "POTMM_configurable",
                    "Readout_results",
                    "Readout_results_bond2",
                    "Rayleigh_Sommerfeld_Diffraction",
                    "Grover_POTMM_bond2_configurable",
                } and module not in local_modules:
                    errors.append(
                        f"Unresolved local import {module!r} in "
                        f"{path.relative_to(ROOT)}"
                    )

    if errors:
        print("Source-tree validation failed:")
        for error in errors:
            print(" -", error)
        return 1

    python_files = list(ROOT.glob("*/*.py"))
    print(f"Source-tree validation passed for {len(python_files)} Python files.")
    print("This check does not execute PyTorch or the optical propagator.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
