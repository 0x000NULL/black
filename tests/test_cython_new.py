"""Regression tests for C++ constructor allocation in Cython."""

import pytest

import black
from black.parsing import InvalidInput


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x=new Foo(1,2) # comment\n", "x = new Foo(1, 2)  # comment\n"),
        ("x=new vector[double](2)\n", "x = new vector[double](2)\n"),
        ("x=new Foo(new Bar(2))\n", "x = new Foo(new Bar(2))\n"),
        ("x=f(new Foo(1),new Foo(2))\n", "x = f(new Foo(1), new Foo(2))\n"),
        ("new=1\nx=new(2)\n", "new = 1\nx = new(2)\n"),
        ("x=new+1\n", "x = new + 1\n"),
        ("x=obj.new(2)\n", "x = obj.new(2)\n"),
        ("def new(x):\n return x\n", "def new(x):\n    return x\n"),
    ],
)
def test_cython_new(source, expected):
    pytest.importorskip("Cython")
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected


def test_python_new_is_not_keyword():
    mode = black.Mode(preview=True)
    assert black.format_str("new=1\nx=new(2)\n", mode=mode) == "new = 1\nx = new(2)\n"
    with pytest.raises(InvalidInput):
        black.format_str("x=new Foo(1)\n", mode=mode)
