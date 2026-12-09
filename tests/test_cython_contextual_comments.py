"""Contextual Cython comment equivalence."""

import pytest

import black
from black.cython_safety import assert_cython_equivalent
from black.parsing import ASTSafetyError


@pytest.mark.parametrize("prefix", ['include "missing.pxi"\n', "DEF A = 2\n"])
def test_contextual_ast_with_comment_after_expanded_statements(prefix):
    pytest.importorskip("Cython")
    source = prefix + "x=1; y=2\n# next statement\nz=3\n"
    result = black.format_file_contents(
        source, fast=False, mode=black.Mode(is_pyx=True, preview=True)
    )
    assert "x = 1\ny = 2\n# next statement\nz = 3" in result
    for changed in (
        result.replace("y = 2\n# next statement", "# next statement\ny = 2"),
        result.replace("y = 2", "y = 4"),
        result.replace("# next statement", "# changed"),
    ):
        with pytest.raises(ASTSafetyError):
            assert_cython_equivalent(source, changed)


def test_contextual_ast_does_not_relax_directive_anchors():
    pytest.importorskip("Cython")
    source = 'include "missing.pxi"\nx=1; y=2\n# fmt: off\nz=3\n# fmt: on\n'
    changed = source.replace("x=1; y=2", "x=1\ny=2")
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(source, changed)


@pytest.mark.parametrize("prefix", ['include "missing.pxi"\n', "DEF A = 2\n"])
def test_contextual_ast_accepts_unchanged_ambiguous_comment_fingerprints(prefix):
    pytest.importorskip("Cython")
    from black.cython_safety import _comment_anchors, fingerprint

    # Repeated tokens make the alternative anchor comparison ambiguous, but
    # the original logical comment fingerprints are identical. Splitting
    # statements after the comment requires the contextual AST comparison.
    source = prefix + "x=1\n" * 100 + "# repeated\n" + "x=1\n" * 100 + "x=1; y=2\n"
    mode = black.Mode(is_pyx=True, preview=True)
    result = black.format_str(source, mode=mode)
    assert fingerprint(source)[-1] == fingerprint(result)[-1]
    with pytest.raises(ValueError, match="ambiguous comment anchor"):
        _comment_anchors(source)
    assert black.format_file_contents(source, fast=False, mode=mode) == result
    assert black.format_str(result, mode=mode) == result
    for changed in (
        result.replace("y = 2", "y = 3"),
        result.replace("# repeated", "# changed"),
        result.replace("# repeated\nx = 1", "x = 1\n# repeated"),
    ):
        with pytest.raises(ASTSafetyError):
            assert_cython_equivalent(source, changed)
