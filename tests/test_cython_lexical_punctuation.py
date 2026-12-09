"""Narrow lexical equivalence for context-dependent Cython source."""

import pytest

pytest.importorskip("Cython")
from black.cython_safety import assert_cython_equivalent, fingerprint
from black.parsing import ASTSafetyError


def contextual(code):
    return "IF FLAG:\n" + "".join("    " + line + "\n" for line in code.splitlines())


@pytest.mark.parametrize(
    "before, after",
    [
        ("x = <Foo>bar", "x = (<Foo>bar)"),
        ("x = None", "x = (None)"),
        ("x = f(a) if b else c", "x = (f(a) if b else c)"),
        ("if a > b:\n    pass", "if (a > b):\n    pass"),
        ("from foo import (a, b)", "from foo import (a, b,)"),
        ("from foo cimport (a, b)", "from foo cimport (a, b,)"),
        (r"x = b'\0'", r'x = b"\0"'),
        (r"x = b'\n\0'", r'x = b"\n\0"'),
    ],
)
def test_lexical_optional_punctuation(before, after):
    src, dst = contextual(before), contextual(after)
    assert fingerprint(src)[0] == "lexical"
    assert fingerprint(dst)[0] == "lexical"
    assert_cython_equivalent(src, dst)


@pytest.mark.parametrize(
    "before, after",
    [
        ("x = (1,)", "x = (1)"),
        ("x = (a + b) * c", "x = a + b * c"),
        ("x = (<Foo>bar).field", "x = <Foo>bar.field"),
        ("x = f(a, b)", "x = f(ab)"),
        ("if (a, b):\n    pass", "if a:\n    pass"),
        ("from foo import (a, b)", "from foo import (a, c,)"),
        (r"x = b'\0'", r'x = b"\1"'),
        (r"x = b'\0'", r'x = "\0"'),
        ("x = (a) # one", "x = a # two"),
        ("x = (a) # one", "# one\nx = a"),
    ],
)
def test_lexical_punctuation_semantic_changes_rejected(before, after):
    with pytest.raises(ASTSafetyError):
        assert_cython_equivalent(contextual(before), contextual(after))
