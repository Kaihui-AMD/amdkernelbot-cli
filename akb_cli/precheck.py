"""Local checks before uploading a submission: the API and the runner apply the same rules
(runner/akb_runner/submission_check.py in the platform's repository; keep the two in step), but
failing here saves a round trip and a queue slot.

A submission is one Python file that defines `custom_kernel(data)`. A problem can forbid words
in it; the default forbids "stream", because the timer measures the default stream only.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

DEFAULT_FORBIDDEN = ("stream",)
ENTRY_POINT = "custom_kernel"


@dataclass
class LocalCheck:
    ok: bool
    reason: str = ""
    message: str = ""


def _binds_name(node: ast.AST, name: str) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == name
    if isinstance(node, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    if isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        return isinstance(node.target, ast.Name) and node.target.id == name
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return any((alias.asname or alias.name.split(".")[0]) == name for alias in node.names)
    return False


def defines_entry_point(tree: ast.Module, name: str = ENTRY_POINT) -> bool:
    stack = list(tree.body)
    while stack:
        node = stack.pop()
        if _binds_name(node, name):
            return True
        if isinstance(node, (ast.If, ast.With, ast.AsyncWith)):
            stack.extend(node.body)
            stack.extend(getattr(node, "orelse", []))
        elif isinstance(node, ast.Try) or type(node).__name__ == "TryStar":
            stack.extend(node.body)
            stack.extend(node.orelse)
            stack.extend(node.finalbody)
            for handler in node.handlers:
                stack.extend(handler.body)
    return False


def check_local(data: bytes, max_bytes: int = 1048576, forbidden=DEFAULT_FORBIDDEN) -> LocalCheck:
    if not data:
        return LocalCheck(False, "empty_submission", "the submission is empty")
    if len(data) > max_bytes:
        return LocalCheck(False, "submission_too_large", f"the submission is {len(data)} bytes, the limit is {max_bytes}")
    if b"\x00" in data:
        return LocalCheck(False, "binary_submission", "the submission contains NUL bytes; submit a Python source file")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as e:
        return LocalCheck(False, "not_utf8", f"the submission is not valid UTF-8 ({e.reason} at byte {e.start})")
    lowered = text.lower()
    for word in forbidden:
        if word.lower() in lowered:
            why = (" (work on a non-default stream would escape the timer, which waits for the default stream)"
                   if word.lower() == "stream" else "")
            return LocalCheck(False, "forbidden_word", f'the submission contains "{word}", which this problem does '
                                                       f"not allow{why}")
    try:
        tree = ast.parse(text, filename="submission.py")
    except SyntaxError as e:
        return LocalCheck(False, "syntax_error", f"line {e.lineno}: {e.msg}")
    if not defines_entry_point(tree):
        return LocalCheck(False, "missing_custom_kernel",
                          f"submission.py must define a top-level function {ENTRY_POINT}(data)")
    return LocalCheck(True)
