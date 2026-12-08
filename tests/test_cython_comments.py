"""Regression tests for comments on Cython declarations and arguments."""

import pytest

import black
from black.cython_safety import assert_cython_equivalent
from black.parsing import ASTSafetyError


def test_commented_arguments_remain_separate():
    pytest.importorskip("Cython")
    source = """cdef int f(
    int a,  # first
    int b,  # second
    int c
):
    return a+b+c
"""
    expected = """cdef int f(
    int a,  # first
    int b,  # second
    int c,
):
    return a + b + c
"""
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            source,
            "cdef int f(int a, int b, int c):  # first  # second\n    return a+b+c\n",
        )


@pytest.mark.parametrize("declaration", ["int f(int x)", "int field"])
def test_comment_after_declaration_terminator(declaration):
    pytest.importorskip("Cython")
    source = f'cdef extern from "x.h":\n    {declaration}; # description\n'
    expected = f'cdef extern from "x.h":\n    {declaration}  # description\n'
    mode = black.Mode(is_pyx=True, is_pxd=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            source,
            f'cdef extern from "x.h":\n    {declaration}\n    # description\n',
            pxd=True,
        )
