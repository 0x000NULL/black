"""Regression tests for contextual ASTs and C++ template pointers."""

import pytest

pytest.importorskip("Cython")
import black
from black.cython_safety import assert_cython_equivalent
from black.parsing import ASTSafetyError, InvalidInput


def safe(source, *, pxd=False):
    mode = black.Mode(is_pyx=True, is_pxd=pxd)
    try:
        result = black.format_file_contents(source, fast=False, mode=mode)
    except black.NothingChanged:
        result = source
    assert black.format_str(result, mode=mode) == result
    return result


def test_template_pointer():
    source = """cdef extern from "x.hpp":
    cppclass X[T]:
        pass
    ctypedef X[void (*)() noexcept nogil] Callback
"""
    safe(source, pxd=True)


@pytest.mark.parametrize("source", ["x=f(*)\n", "x=f(*,x)\n", "x=f(a,*)\n"])
def test_bare_star_not_accepted_in_calls(source):
    with pytest.raises(InvalidInput):
        black.format_str(source, mode=black.Mode(is_pyx=True))


def test_comment_indentation_preserved():
    source = """cdef extern from "x.h":
# Section A
    int f(int x,int y)
        # documentation for f
    int g(int x,int y)
"""
    result = safe(source, pxd=True)
    assert "\n# Section A\n" in result
    assert "\n        # documentation for f\n" in result
    assert "f(int x, int y)" in result


def test_comments_and_directive_after_expanded_suite():
    source = "# cython: language_level=3\nif x: y=2\nz=3 # comment\n"
    result = safe(source)
    assert result.startswith("# cython: language_level=3\n")
    assert "z = 3  # comment" in result


def test_directive_change_rejected_with_other_comments():
    before = "# cython: language_level=3\nif x: y=2\nz=3 # comment\n"
    after = "# cython: language_level=2\nif x:\n    y=2\nz=3 # comment\n"
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(before, after)


@pytest.mark.parametrize("prefix", ['include "not_available.pxi"\n', "DEF A = 2\n"])
def test_contextual_ast_redundant_parentheses(prefix):
    assert_cython_equivalent(prefix + "x=(1+2)\n", prefix + "x=1+2\n")
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(prefix + "x=(1+2)*3\n", prefix + "x=1+2*3\n")


@pytest.mark.parametrize(
    "before,after",
    [
        ('include "a.pxi"\nx=1\n', 'include "b.pxi"\nx=1\n'),
        ('include "a.pxi"\nx=1\n', 'x=1\ninclude "a.pxi"\n'),
        ("DEF A = 1\nx=A\n", "DEF A = 2\nx=A\n"),
        ("DEF A = 1\nDEF B = 2\nx=A\n", "DEF B = 2\nDEF A = 1\nx=A\n"),
        ("IF A:\n    x=1\nELSE:\n    x=2\n", "IF A:\n    x=1\nELSE:\n    x=3\n"),
        ('include "a.pxi"\nx=1 # here\ny=2\n', 'include "a.pxi"\nx=1\ny=2 # here\n'),
    ],
)
def test_contextual_changes_rejected(before, after):
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(before, after)
