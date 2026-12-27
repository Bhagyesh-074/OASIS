"""AST static analysis tests enforcing package independence and determinism (FR-28, ADR-014)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import ClassVar


def _get_injection_source_files() -> list[Path]:
    """Return all Python source files in src/oasis/eval/injection/."""
    pkg_dir = Path(__file__).resolve().parents[4] / "src" / "oasis" / "eval" / "injection"
    assert pkg_dir.is_dir(), f"Expected directory at {pkg_dir}"
    py_files = list(pkg_dir.glob("*.py"))
    assert len(py_files) >= 5, f"Expected at least 5 Python files in {pkg_dir}, got {len(py_files)}"
    return py_files


class TestPackageIndependenceAST:
    """Verifies that eval/injection has zero imports from rtpm, replacement, cm, or xai."""

    FORBIDDEN_PACKAGES = ("oasis.rtpm", "oasis.replacement", "oasis.cm", "oasis.xai")

    def test_no_imports_from_supervisory_modules(self) -> None:
        violations: list[str] = []
        for file_path in _get_injection_source_files():
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for forbidden in self.FORBIDDEN_PACKAGES:
                            if alias.name.startswith(forbidden):
                                violations.append(
                                    f"{file_path.name}:{node.lineno}: import {alias.name}"
                                )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    for forbidden in self.FORBIDDEN_PACKAGES:
                        if node.module.startswith(forbidden):
                            violations.append(
                                f"{file_path.name}:{node.lineno}: from {node.module} import ..."
                            )

        assert not violations, "eval/injection must not import from supervisory components:\n" + "\n".join(violations)


class TestDeterminismAST:
    """Verifies that eval/injection contains no builtin hash() or global random function calls."""

    GLOBAL_RANDOM_FUNCTIONS: ClassVar[frozenset[str]] = frozenset(
        {
            "random", "choice", "choices", "sample", "randint", "randrange",
            "uniform", "shuffle", "seed", "gauss", "normalvariate",
        }
    )

    def test_no_builtin_hash_calls(self) -> None:
        violations: list[str] = []
        for file_path in _get_injection_source_files():
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "hash"
                ):
                    violations.append(
                        f"{file_path.name}:{node.lineno}: builtin hash() call"
                    )

        assert not violations, "Forbidden builtin hash() calls found:\n" + "\n".join(violations)

    def test_no_global_random_usage(self) -> None:
        violations: list[str] = []
        for file_path in _get_injection_source_files():
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
            for node in ast.walk(tree):
                # Check: from random import choice, randint, etc.
                if isinstance(node, ast.ImportFrom) and node.module == "random":
                    for alias in node.names:
                        if alias.name in self.GLOBAL_RANDOM_FUNCTIONS:
                            violations.append(
                                f"{file_path.name}:{node.lineno}: from random import {alias.name}"
                            )
                # Check: random.choice(...), random.random(...)
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "random"
                    and node.func.attr in self.GLOBAL_RANDOM_FUNCTIONS
                ):
                    violations.append(
                        f"{file_path.name}:{node.lineno}: random.{node.func.attr}() call"
                    )

        assert not violations, "Forbidden global random calls found:\n" + "\n".join(violations)
