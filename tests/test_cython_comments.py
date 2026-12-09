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


def test_indentation_after_declaration_semicolon_removal():
    pytest.importorskip("Cython")
    source = """cdef extern from "x.h":
    int field;  # first line
                    # continued description
    int other;
"""
    expected = """cdef extern from "x.h":
    int field  # first line
                    # continued description
    int other
"""
    mode = black.Mode(is_pyx=True, is_pxd=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected


def test_indentation_restoration_does_not_hide_relocated_comment():
    from black.cython_safety import restore_comment_indentation

    source = "cdef int x=1\n        # description\ncdef int y=2\n"
    moved = "cdef int x = 1\ncdef int y = 2\n# description\n"
    assert restore_comment_indentation(source, moved) == moved


def test_indentation_restoration_does_not_modify_directives():
    from black.cython_safety import restore_comment_indentation

    source = "cdef int x=1\n    # fmt: on\ncdef int y=2\n"
    changed = "cdef int x = 1\n# fmt: on\ncdef int y = 2\n"
    assert restore_comment_indentation(source, changed) == changed


def test_comment_anchor_next_to_multiline_literal():
    pytest.importorskip("Cython")
    source = '''cdef extern from "x.h":
    """int x;
    """
    int x; # description
'''.replace('"""', "'''")
    mode = black.Mode(is_pyx=True, is_pxd=True, preview=True)
    formatted = black.format_file_contents(source, fast=False, mode=mode)
    assert '"""int x;' in formatted
    assert "int x  # description" in formatted
    assert black.format_str(formatted, mode=mode) == formatted
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            source, formatted.replace("int x;", "int y;"), pxd=True
        )
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            source,
            formatted.replace("int x  # description", "# description\n    int x"),
            pxd=True,
        )


def test_paired_fmt_region_at_dedent():
    pytest.importorskip("Cython")
    source = """cdef int f(int x):
    # fmt: off
    return x+1
    # ELSE
#     return x
    # ENDIF
    # fmt: on

cdef int y=2
"""
    expected = source.replace("y=2", "y = 2")
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected


@pytest.mark.parametrize("change", ["payload", "unpaired", "relocated"])
def test_fmt_region_restoration_rejects_uncertain_matches(change):
    from black.cython_safety import restore_fmt_regions

    source = "# fmt: off\ncdef int x=1\n# fmt: on\ncdef int y=2\n"
    if change == "payload":
        dst = source.replace("x=1", "x=3")
    elif change == "unpaired":
        dst = source.replace("# fmt: on\n", "")
    else:
        dst = source.replace("# fmt: on\ncdef int y=2", "cdef int y=2\n# fmt: on")
    assert restore_fmt_regions(source, dst) == dst


def test_comment_after_logical_operator():
    pytest.importorskip("Cython")
    source = """cdef f(int a, int b, int c):
    while (a > 0 and  # first
                      # second
           (b < 0 or
            # third
            c > 0)):
        pass
"""
    mode = black.Mode(is_pyx=True, preview=True)
    formatted = black.format_file_contents(source, fast=False, mode=mode)
    assert "and  # first" in formatted
    assert "                      # second" in formatted
    assert black.format_str(formatted, mode=mode) == formatted
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            source,
            formatted.replace(
                "a > 0\n        and  # first", "a > 0  # first\n        and"
            ),
        )


def test_comment_indentation_near_float_spelling():
    pytest.importorskip("Cython")
    source = "cdef double f():\n  # before\n  x=1024.\n  # after\n  return x\n"
    expected = "cdef double f():\n  # before\n    x = 1024.0\n  # after\n    return x\n"
    mode = black.Mode(is_pyx=True, preview=True)
    assert black.format_file_contents(source, fast=False, mode=mode) == expected
    assert black.format_str(expected, mode=mode) == expected
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(source, expected.replace("1024.0", "1024.1"))
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            source,
            expected.replace("  # after\n    return x\n", "    return x\n  # after\n"),
        )
