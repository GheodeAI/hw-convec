"""Formatting-insensitive code fingerprints: Python files are hashed by their AST without docstrings."""

import ast
from pathlib import Path


def source_fingerprint(text):
    tree = ast.parse(text)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(body, list)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body[0].value.value = ""
    return ast.dump(tree).encode()


def file_fingerprint(path):
    path = Path(path)
    if path.suffix == ".py":
        return source_fingerprint(path.read_text(encoding="utf-8"))
    return path.read_bytes()
