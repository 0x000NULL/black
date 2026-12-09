"""Regression tests for compiler-generated types in Cython syntax trees."""

import pytest

pytest.importorskip("Cython")
import black
from black.cython_safety import assert_cython_equivalent
from black.parsing import ASTSafetyError


def test_python_class_docstring():
    source = 'class X:\n    """doc"""\n    x=1\n'
    expected = 'class X:\n    """doc"""\n\n    x = 1\n'
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    with pytest.raises(black.NothingChanged):
        black.format_file_contents(expected, fast=False, mode=mode)


@pytest.mark.parametrize("replacement", ['"""changed"""', '"""doc"""\n    y=2'])
def test_class_docstring_and_body_changes_rejected(replacement):
    source = 'class X:\n    """doc"""\n    x=1\n'
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(source, source.replace('"""doc"""', replacement))
