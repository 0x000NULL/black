"""Regression tests for real-world Cython syntax and conservative safety."""

import pytest

pytest.importorskip("Cython")
import black
from black.cython_safety import assert_cython_equivalent
from black.parsing import ASTSafetyError


def format_safe(source, *, pxd=False, line_length=88):
    mode = black.Mode(is_pyx=True, is_pxd=pxd, line_length=line_length)
    try:
        result = black.format_file_contents(source, fast=False, mode=mode)
    except black.NothingChanged:
        result = source
    assert black.format_str(result, mode=mode) == result
    return result


@pytest.mark.parametrize(
    "source,pxd",
    [
        ("cdef extern from *:\n    ctypedef struct T:\n        int x,as\n", True),
        ("cdef void f(object o):\n    o.as=1\n", False),
        (
            'cdef extern from *:\n    ctypedef int (*F "c_F")(int x) noexcept nogil\n',
            True,
        ),
        ("ctypedef int MyInt;\n", True),
        ("cdef (int*) p=NULL\n", False),
        ("cdef (int,int) f(int x):\n    return x,x\n", False),
        ("cdef void f(void *p):\n    (<void (*)(int) noexcept nogil>p)(1)\n", False),
        ("ctypedef fused T:\n    (float complex)\n    (double complex)\n", True),
    ],
)
def test_declarations(source, pxd):
    format_safe(source, pxd=pxd)


def test_cpp_template_no_added_comma():
    source = (
        'cdef extern from "x.hpp" namespace "std":\n    cdef cppclass'
        " X[A=*,B=*,C=*,D=*,E=*]:\n        pass\n"
    )
    result = format_safe(source, pxd=True, line_length=30)
    assert "E=*,\n" not in result


def test_cpp_static_methods_separate_lines():
    source = (
        'cdef extern from "x.hpp":\n    cppclass X[T]:\n        const int data\n       '
        " @staticmethod\n        T min()\n"
    )
    result = format_safe(source, pxd=True)
    assert "        const int data" in result.splitlines()
    assert "        @staticmethod" in result.splitlines()


def test_compiler_directive_spelling():
    source = "#cython: language_level=3\n#distutils: language=c++\ncdef int x=1\n"
    result = format_safe(source)
    assert result.startswith("#cython: language_level=3\n#distutils: language=c++\n")


def test_float_spelling_not_value():
    assert_cython_equivalent("cdef double x=1.\n", "cdef double x=1.0\n")
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent("cdef double x=1.\n", "cdef double x=1.1\n")


@pytest.mark.parametrize(
    ("original", "formatted"),
    [(".5", "0.5"), ("1E-4", "1e-4"), (".5E+2", "0.5e+2"), ("1.E2", "1.0e2")],
)
def test_float_spelling_variants(original, formatted):
    assert_cython_equivalent(
        f"cdef double x={original}\n", f"cdef double x={formatted}\n"
    )


@pytest.mark.parametrize(
    ("original", "changed"),
    [(".5", "0.6"), ("1E-4", "1e-5"), ("1.00000000000000001", "1.0")],
)
def test_float_spelling_preserves_digits(original, changed):
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(
            f"cdef double x={original}\n", f"cdef double x={changed}\n"
        )


def test_contextual_hex_and_escaped_string():
    prefix = 'include "missing.pxi"\n'
    assert_cython_equivalent(
        prefix + "x=0xABC\ny=b'\\r\\n'\n", prefix + 'x=0xabc\ny=b"\\r\\n"\n'
    )
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(prefix + "x=0xABC\n", prefix + "x=0xABD\n")
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(prefix + "y=b'\\r\\n'\n", prefix + 'y=b"\\n\\n"\n')


def test_contextual_optional_argument_commas():
    prefix = 'include "missing.pxi"\n'
    assert_cython_equivalent(
        prefix + "cdef int f(int x,):\n    return g(x,)\n",
        prefix + "cdef int f(int x):\n    return g(x)\n",
    )
    assert_cython_equivalent(prefix + "x=1;\n", prefix + "x=1\n")


@pytest.mark.parametrize(
    "before,after",
    [
        ("x=(1,)", "x=(1)"),
        ("x=a[1,]", "x=a[1]"),
        ("x=f(1,2)", "x=f(12)"),
        ("x=1;y=2", "x=1y=2"),
        ("x=f(1,) # one", "x=f(1) # changed"),
        ("x=f(1,) # one", "# one\nx=f(1)"),
    ],
)
def test_contextual_rejects_semantic_or_comment_change(before, after):
    prefix = 'include "missing.pxi"\n'
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(prefix + before + "\n", prefix + after + "\n")


def test_contextual_collection_commas_and_unnamed_pointer():
    prefix = 'include "missing.pxi"\n'
    assert_cython_equivalent(
        prefix + "x=(1,2,)\ny={1,}\nz=[1,]\nw={1:2,}\n",
        prefix + "x=(1,2)\ny={1}\nz=[1]\nw={1:2}\n",
    )
    assert_cython_equivalent(
        prefix + "cdef extern from *:\n    int f(char *,)\n",
        prefix + "cdef extern from *:\n    int f(char *)\n",
        pxd=True,
    )
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(prefix + "x=(1,)\n", prefix + "x=(1)\n")
