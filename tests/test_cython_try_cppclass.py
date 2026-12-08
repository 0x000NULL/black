"""Regression tests for Cython try/else and inherited C++ declarations."""

import pytest

import black
from black.parsing import InvalidInput


@pytest.mark.parametrize("finally_clause", ["", "finally:\n    cleanup()\n"])
def test_try_else_without_except(finally_clause):
    pytest.importorskip("Cython")
    source = "try:\n    x=1\nelse:\n    x=2\n" + finally_clause
    expected = "try:\n    x = 1\nelse:\n    x = 2\n" + finally_clause
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected
    with pytest.raises(InvalidInput):
        black.format_str(source, mode=black.Mode(preview=True))


@pytest.mark.parametrize("prefix", ["", "cdef "])
@pytest.mark.parametrize("pxd", [False, True])
def test_inherited_cppclass(prefix, pxd):
    pytest.importorskip("Cython")
    source = (
        'cdef extern from "example.hpp":\n'
        f"    {prefix}cppclass Derived(Base):\n"
        "        Derived(int x,int y) except +\n"
        "        int field\n"
    )
    expected = source.replace("x,int", "x, int")
    mode = black.Mode(is_pyx=True, is_pxd=pxd, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected


@pytest.mark.parametrize("cython", [False, True])
def test_cppclass_identifier(cython):
    source = "def cppclass(x):\n    return x+1\n"
    expected = source.replace("x+1", "x + 1")
    assert (
        black.format_str(source, mode=black.Mode(is_pyx=cython, preview=True))
        == expected
    )


def test_nested_cppclass_forward_declarations():
    pytest.importorskip("Cython")
    source = """cdef extern from "example.hpp":
    cppclass Outer:
        cppclass Inner
        cppclass Derived(Inner):
            Derived(int x,int y) except +
        cppclass Inner:
            int field
"""
    mode = black.Mode(is_pyx=True, is_pxd=True, preview=True)
    result = black.format_file_contents(source, fast=False, mode=mode)
    assert "        cppclass Inner\n        cppclass Derived(Inner):\n" in result
    assert "            Derived(int x, int y) except +\n" in result
    assert black.format_str(result, mode=mode) == result
