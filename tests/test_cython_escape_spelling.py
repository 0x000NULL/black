"""Escape spelling can be significant in Cython's bytes representation."""

import pytest

import black
from black.cython_safety import assert_cython_equivalent
from black.parsing import ASTSafetyError


@pytest.mark.parametrize(
    "literal",
    [r'"\U0001F92A"', r'"\u00AF"', r'"\xAF"', r'b"\U0001F92A"', r'f"\u00AF{1}"'],
)
def test_cython_preserves_escape_spelling(literal):
    pytest.importorskip("Cython")
    mode = black.Mode(is_pyx=True, preview=True)
    expected = f"x = {literal}\n"
    assert (
        black.format_file_contents(f"x={literal}\n", fast=False, mode=mode) == expected
    )
    with pytest.raises(black.NothingChanged):
        black.format_file_contents(expected, fast=False, mode=mode)


def test_cython_bytes_representation_is_checked():
    pytest.importorskip("Cython")
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(r'x="\U0001F92A"' + "\n", r'x="\U0001f92a"' + "\n")


def test_python_escape_normalization_unchanged():
    assert black.format_str(r'x="\U0001F92A"' + "\n", mode=black.Mode()) == (
        r'x = "\U0001f92a"' + "\n"
    )
