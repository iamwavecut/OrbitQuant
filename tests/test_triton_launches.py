"""Launches of Triton kernels name the options whose defaults change between Triton versions."""

import ast
from pathlib import Path

import orbitquant

SOURCE = Path(orbitquant.__file__).parent


def _is_kernel(node):
    return isinstance(node, ast.FunctionDef) and any(
        ast.unparse(decorator) == "triton.jit" for decorator in node.decorator_list
    )


def test_every_launch_sets_fp_fusion():
    # Triton 3.10 turns the fusion of a product and a sum off by default. That changes the output
    # bits and the speed of a kernel that relies on the default.
    launches, missing = 0, []
    for path in sorted(SOURCE.rglob("*.py")):
        nodes = list(ast.walk(ast.parse(path.read_text(encoding="utf-8"))))
        if not any(map(_is_kernel, nodes)):
            continue
        for node in nodes:
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                launches += 1
                if "enable_fp_fusion" not in {keyword.arg for keyword in node.keywords}:
                    missing.append(f"{path.name}:{node.lineno}")
    assert launches > 70
    assert not missing
