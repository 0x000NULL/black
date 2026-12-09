"""Cython-only integer suffixes and string prefixes."""

import pytest

import black
from black.parsing import InvalidInput


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("cdef unsigned int x=0xffffffffu\n", "cdef unsigned int x = 0xffffffffu\n"),
        ("x=281474976710655ULL\n", "x = 281474976710655ULL\n"),
        ("x=123L # comment\n", "x = 123L  # comment\n"),
        ("cdef char x=c'\\0'\n", "cdef char x = c'\\0'\n"),
        ('x=ur"abc"\n', 'x = ur"abc"\n'),
        ("x=\"123ULL\" # c'a'\n", "x = \"123ULL\"  # c'a'\n"),
    ],
)
def test_cython_literals(source, expected):
    pytest.importorskip("Cython")
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected


@pytest.mark.parametrize("source", ["x=123ULL\n", "x=c'a'\n", 'x=ur"abc"\n'])
def test_python_rejects_cython_literals(source):
    with pytest.raises(InvalidInput):
        black.format_str(source, mode=black.Mode(preview=True))


@pytest.mark.parametrize("source", ["x=123 ULL\n", "x=c 'a'\n"])
def test_only_adjacent_tokens_join(source):
    with pytest.raises(InvalidInput):
        black.format_str(source, mode=black.Mode(is_pyx=True, preview=True))


def test_qualified_sizeof():
    pytest.importorskip("Cython")
    mode = black.Mode(is_pyx=True, preview=True)
    source = "cimport cython\ncdef int x=cython.sizeof(int)\n"
    expected = "cimport cython\n\ncdef int x = cython.sizeof(int)\n"
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected
