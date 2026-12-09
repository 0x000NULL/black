"""Safety checks for semicolon-separated Cython statements."""

import pytest

pytest.importorskip("Cython")
import black
from black.cython_safety import assert_cython_equivalent
from black.parsing import ASTSafetyError

SOURCE = "cdef int f(int x):\n    x += 1; x *= 2\n    return x\n"
EXPECTED = "cdef int f(int x):\n    x += 1\n    x *= 2\n    return x\n"


def test_split_statements():
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(SOURCE, fast=False, mode=mode) == EXPECTED
    with pytest.raises(black.NothingChanged):
        black.format_file_contents(EXPECTED, fast=False, mode=mode)


@pytest.mark.parametrize(
    "changed",
    [
        EXPECTED.replace("x += 1\n    x *= 2", "x *= 2\n    x += 1"),
        EXPECTED.replace("    x *= 2\n", ""),
        EXPECTED.replace("x *= 2", "x *= 3"),
    ],
)
def test_changed_statements_rejected(changed):
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(SOURCE, changed)


def test_control_flow_boundary_preserved():
    source = "cdef int f(int x):\n    if x: x += 1; x *= 2\n    return x\n"
    expected = (
        "cdef int f(int x):\n    if x:\n        x += 1\n        x *= 2\n    return x\n"
    )
    assert_cython_equivalent(source, expected)
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(source, expected.replace("        x *=", "    x *="))
