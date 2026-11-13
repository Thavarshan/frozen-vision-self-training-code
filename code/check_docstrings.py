#!/usr/bin/env python3
"""Check maintained Python modules for multiline Google-style docstrings.

Archived notebook cells are intentionally outside the configured file roots.
The checker uses Python's syntax tree so nested functions, test fixtures, and
private helpers receive the same documentation requirements as public APIs.
"""

import argparse
import ast
import re
from pathlib import Path
from typing import TypeAlias

Documentable: TypeAlias = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


def _documented_nodes(tree: ast.Module) -> list[Documentable]:
    """Return module, class, and callable nodes in source order.

    Args:
        tree: Parsed module syntax tree.

    Returns:
        Nodes that define module, class, function, or method documentation.

    Notes:
        Visiting nested definitions catches local test helpers and callbacks as
        well as top-level functions; decorators do not change the contract.
    """
    nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    return sorted(nodes, key=lambda node: getattr(node, "lineno", 0))


def _unannotated_module_assignments(tree: ast.Module) -> list[tuple[int, str]]:
    """List module-scope names assigned without an explicit type annotation.

    Args:
        tree: Parsed source module whose top-level declarations are reviewed.

    Returns:
        Source line and target name for every unannotated assignment.

    Notes:
        Explicit module-level types make constant registries, path roots, and
        serialized-schema helpers reviewable without relying on inference that
        can become too broad when a value changes.
    """
    unannotated: list[tuple[int, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, (ast.Name, ast.Tuple, ast.List)):
                    names = [child.id for child in ast.walk(target) if isinstance(child, ast.Name)]
                    unannotated.extend((node.lineno, name) for name in names)
    return unannotated


def _required_sections(node: Documentable, docstring: str) -> list[str]:
    """Determine Google-style sections required by one documented callable.

    Args:
        node: Class or function whose signature and body are checked.
        docstring: Already extracted docstring text.

    Returns:
        Missing section labels, if any.

    Notes:
        ``self`` and ``cls`` are implicit receiver arguments. ``Args`` is
        mandatory for other parameters. A return section is mandatory when
        the function has an explicit non-None return annotation or yields.
    """
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return []
    lines = docstring.splitlines()
    sections = {line.strip().rstrip(":") for line in lines}
    required: list[str] = []
    parameters = [
        argument.arg
        for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
        if argument.arg not in {"self", "cls"}
    ]
    if node.args.vararg is not None:
        parameters.append(node.args.vararg.arg)
    if node.args.kwarg is not None:
        parameters.append(node.args.kwarg.arg)
    if parameters and "Args" not in sections:
        required.append("Args")
    elif parameters:
        args_index = next(index for index, line in enumerate(lines) if line.strip() == "Args:")
        args_lines = lines[args_index + 1 :]
        documented_parameters: set[str] = set()
        for line in args_lines:
            if re.match(r"^\s*[A-Z][A-Za-z ]+:\s*$", line):
                break
            match = re.match(r"^\s+([*]{0,2}[A-Za-z_]\w*):", line)
            if match:
                documented_parameters.add(match.group(1).lstrip("*"))
        missing_parameters = [name for name in parameters if name not in documented_parameters]
        if missing_parameters:
            required.append(f"Args entries for {', '.join(missing_parameters)}")
    returns_value = node.returns is not None and not (
        isinstance(node.returns, ast.Constant) and node.returns.value is None
    )
    yields_value = any(isinstance(child, (ast.Yield, ast.YieldFrom)) for child in ast.walk(node))
    if yields_value:
        if "Yields" not in sections:
            required.append("Yields")
    elif returns_value and "Returns" not in sections:
        required.append("Returns")
    raises_explicitly = any(
        isinstance(child, ast.Raise) and child.exc is not None for child in ast.walk(node)
    )
    if raises_explicitly and "Raises" not in sections:
        required.append("Raises")
    if "Notes" not in sections:
        required.append("Notes")
    return required


def check_file(path: Path) -> list[str]:
    """Check module and definition docstrings for required multiline detail.

    Args:
        path: Maintained Python source or test file to inspect.

    Returns:
        Human-readable diagnostics; an empty list indicates compliance.

    Raises:
        SyntaxError: If Python cannot parse the selected file.
        OSError: If the file cannot be read.

    Notes:
        A separate summary line and content line are required. Google-style
        section names are recognized only when written as standalone headings.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    issues: list[str] = []
    for line, name in _unannotated_module_assignments(tree):
        issues.append(
            f"{path}:{line}: module-level assignment {name!r} needs an explicit type annotation"
        )
    for node in _documented_nodes(tree):
        docstring = ast.get_docstring(node, clean=False)
        name = getattr(node, "name", "module")
        line = getattr(node, "lineno", 1)
        if not docstring or len(docstring.splitlines()) < 3:
            issues.append(f"{path}:{line}: {name} needs a multiline docstring with a blank line")
            continue
        if docstring.splitlines()[1].strip():
            issues.append(f"{path}:{line}: {name} needs a blank line after its summary")
        missing = _required_sections(node, docstring)
        if missing:
            issues.append(f"{path}:{line}: {name} is missing sections: {', '.join(missing)}")
    return issues


def python_files(roots: list[Path]) -> list[Path]:
    """Expand source roots into unique Python files in deterministic order.

    Args:
        roots: Python files or directories that define maintained coverage.

    Returns:
        Sorted unique Python paths.

    Raises:
        FileNotFoundError: If any supplied root does not exist.

    Notes:
        Only ``.py`` files are selected, leaving archived notebook cells intact.
    """
    files: set[Path] = set()
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(root)
        files.update([root] if root.is_file() and root.suffix == ".py" else root.rglob("*.py"))
    return sorted(files)


def main(argv: list[str] | None = None) -> int:
    """Parse coverage roots and report all missing documentation.

    Args:
        argv: Optional command-line arguments, mainly for unit tests.

    Returns:
        Zero when all selected Python files meet the docstring contract.

    Raises:
        SystemExit: Through argparse for invalid roots or documentation errors.

    Notes:
        The CI command passes ``code/``, ``tests/``, and ``docs/scripts/`` so
        every maintained Python implementation is checked consistently.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        issues = [issue for path in python_files(args.roots) for issue in check_file(path)]
    except (OSError, SyntaxError) as exc:
        parser.error(str(exc))
    if issues:
        parser.error("\n".join(issues))
    print(f"Google-style multiline docstrings passed for {len(python_files(args.roots))} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
