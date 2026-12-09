import pytest

pytest.importorskip("Cython")
from black.cython_safety import assert_cython_equivalent
from black.parsing import ASTSafetyError


def test_comment_preservation():
    assert_cython_equivalent("cdef int x=1 # keep\n", "cdef int x = 1  # keep\n")


def test_comment_loss():
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent("cdef int x=1 # keep\n", "cdef int x=1\n")


def test_semantic_change():
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent("cdef int x=1\n", "cdef int x=2\n")


def test_pxd():
    assert_cython_equivalent(
        "cdef double square(double x)\n", "cdef double square(double x)\n", pxd=True
    )


def test_pxi():
    assert_cython_equivalent("cdef int x=1\n", "cdef int x = 1\n", pxi=True)


def test_include():
    assert_cython_equivalent(
        'include "unavailable.pxi"\n', "include 'unavailable.pxi'\n"
    )


def test_directive_change():
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            "# cython: boundscheck=False\ncdef int x\n",
            "# cython: boundscheck=True\ncdef int x\n",
        )


def test_builtin_types_and_hex():
    assert_cython_equivalent(
        "cdef object x = 0x7fffffffffffffff\n",
        "cdef object x = 0x7FFFFFFFFFFFFFFF\n",
        pxi=True,
    )
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            "cdef object x = 0x7fffffffffffffff\n",
            "cdef object x = 0x7FFFFFFFFFFFFFFE\n",
            pxi=True,
        )


def test_class_cycle():
    assert_cython_equivalent(
        "class A:\n    def f(self): return 1\n",
        "class A:\n    def f(self):\n        return 1\n",
        pxi=True,
    )


def test_comment_after_expanded_suite():
    src = "if x: y = 2\n# preserve\nz = 3\n"
    dst = "if x:\n    y = 2\n# preserve\nz = 3\n"
    assert_cython_equivalent(src, dst, pxi=True)
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            src, "if x:\n    # preserve\n    y = 2\nz = 3\n", pxi=True
        )
