"""Regression coverage for checked casts and C declaration terminators."""

import pytest

import black
from black.parsing import InvalidInput


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x=<Foo?>obj\n", "x = <Foo?>obj\n"),
        ("x=<Foo ? >obj\n", "x = <Foo?>obj\n"),
        (
            'cdef extern from "x.h":\n    int f(int x);\n',
            'cdef extern from "x.h":\n    int f(int x)\n',
        ),
    ],
)
def test_cython_checked_cast_and_declaration(source, expected):
    pytest.importorskip("Cython")
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected


def test_checked_cast_does_not_enable_python_syntax():
    with pytest.raises(InvalidInput):
        black.format_str("x=<Foo?>obj\n", mode=black.Mode(preview=True))


def test_question_mark_in_string_and_comment():
    source = 'x="?>" # ?>\n'
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_str(source, mode=mode) == 'x = "?>"  # ?>\n'
