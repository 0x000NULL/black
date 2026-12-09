"""Cython's legacy except binding syntax makes tuple parentheses significant."""

import pytest

import black
from black.cython_safety import assert_cython_equivalent
from black.parsing import ASTSafetyError


def test_cython_exception_tuple_preserves_parentheses():
    pytest.importorskip("Cython")
    source = "try:\n    f()\nexcept (KeyError,TypeError):\n    pass\n"
    expected = source.replace("KeyError,TypeError", "KeyError, TypeError")
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            source, expected.replace("(KeyError, TypeError)", "KeyError, TypeError")
        )


def test_python_exception_tuple_still_removes_parentheses():
    source = "try:\n    f()\nexcept (KeyError, TypeError):\n    pass\n"
    mode = black.Mode(preview=True, target_versions={black.TargetVersion.PY314})
    assert black.format_str(source, mode=mode) == source.replace(
        "(KeyError, TypeError)", "KeyError, TypeError"
    )
