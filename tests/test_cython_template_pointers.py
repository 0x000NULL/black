"""Regression tests for C++ pointer template arguments."""

import pytest

import black
from black.parsing import InvalidInput


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("cdef vector[double *] x\n", "cdef vector[double*] x\n"),
        ("cdef vector[int **] x\n", "cdef vector[int**] x\n"),
        ("cdef vector[unsigned int *] x\n", "cdef vector[unsigned int*] x\n"),
        ("cdef vector[vector[int *] *] x\n", "cdef vector[vector[int*]*] x\n"),
        ("cdef pair[int *,double *] x\n", "cdef pair[int*, double*] x\n"),
        ("x=new vector[int *](2)\n", "x = new vector[int*](2)\n"),
        (
            "cdef vector[\n    int *,  # pointer\n] x\n",
            "cdef vector[\n    int*,  # pointer\n] x\n",
        ),
    ],
)
def test_cython_pointer_template(source, expected):
    pytest.importorskip("Cython")
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected


@pytest.mark.parametrize("cython", [False, True])
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x=a[b*c]\n", "x = a[b * c]\n"),
        ("x=a[b**c]\n", "x = a[b**c]\n"),
        ("x=a[*b]\n", "x = a[*b]\n"),
        ("x=a[1:2,:3]\n", "x = a[1:2, :3]\n"),
    ],
)
def test_arithmetic_is_not_a_pointer(source, expected, cython):
    mode = black.Mode(is_pyx=cython, preview=True)
    assert black.format_str(source, mode=mode) == expected


def test_python_rejects_pointer_subscript():
    with pytest.raises(InvalidInput):
        black.format_str("x=a[b*]\n", mode=black.Mode(preview=True))
