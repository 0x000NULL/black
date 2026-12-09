"""Exact float spelling normalization in context-dependent Cython files."""

import pytest

pytest.importorskip("Cython")
import black
from black.cython_safety import assert_cython_equivalent, fingerprint
from black.parsing import ASTSafetyError


@pytest.mark.parametrize(
    "original, formatted", [("0.", "0.0"), (".5", "0.5"), ("1E-4", "1e-4")]
)
def test_contextual_float_spelling(original, formatted):
    source = f"IF FLAG:\n    cdef double x = {original}\n"
    expected = source.replace(original, formatted)
    assert fingerprint(source)[0] == "lexical"
    assert_cython_equivalent(source, expected)
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    with pytest.raises(black.NothingChanged):
        black.format_file_contents(expected, fast=False, mode=mode)


@pytest.mark.parametrize(
    "changed", ["0.51", "5e-1", "0.50000000000000001", "0", "-0.5"]
)
def test_contextual_float_changes_rejected(changed):
    source = "IF FLAG:\n    cdef double x = .5\n"
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(source, source.replace(".5", changed))
