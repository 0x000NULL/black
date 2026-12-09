"""Conservative safety checks for Cython formatting.

The Cython compiler's parser is used without analysis or code generation.
Context-dependent source (includes, compile-time branches and some .pxi
fragments) is checked lexically instead: we never execute compile-time code or
read include files.  A lexical check permits fewer transformations than an AST
check.  Unsupported checks fail closed, unless the caller explicitly uses fast
mode.  This module depends on Cython's private 3.2.x parser API.
"""

from __future__ import annotations

import re
import hashlib
from collections import defaultdict
from io import StringIO
from typing import Any

from blib2to3 import pygram
from blib2to3.pgen2 import token, tokenize

_CONTEXTUAL = frozenset({"include", "DEF", "IF", "ELIF", "ELSE"})
_DIRECTIVE = re.compile(
    r"^\s*(?:cython\s*:|distutils\s*:|coding\s*[:=]|.*?coding\s*[:=]|fmt\s*:|yapf\s*:|type\s*:|noqa\b|!)"
)


def _source(source: str) -> str:
    return source.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") + "\n"


def _comments(source: str) -> tuple:
    """Retain comment text, kind, and logical position, not physical line number.

    Ignore optional parentheses and commas in the anchor, so ordinary Black
    wrapping and trailing comma insertion do not invalidate a comment.
    Deliberately reject other uncertain relocations rather than lose comments.
    Use the formatter's own tokenizer, including its Cython/f-string support.
    """
    result = []
    statement = offset = 0
    for kind, value, start, _end, line in tokenize.tokenize(
        _source(source), pygram.get_cython_grammar()
    ):
        if kind == token.NAME and not value:
            raise ValueError("unrecognized character in Cython source")
        if kind == token.COMMENT:
            content = value[1:].strip()
            directive = bool(_DIRECTIVE.match(content))
            inline = bool(line[: start[1]].strip())
            # Encoding declarations are significant only in the first two lines.
            coding_line = (
                start[0]
                if start[0] <= 2 and re.search(r"coding\s*[:=]", content)
                else None
            )
            result.append((
                content,
                inline,
                statement,
                offset,
                value if directive else None,
                coding_line,
                None if inline else len(line[: start[1]].expandtabs(8)),
            ))
        elif kind == token.NEWLINE:
            if offset:
                statement += 1
            offset = 0
        elif kind not in {token.NL, token.INDENT, token.DEDENT, token.ENDMARKER}:
            if not (kind == token.OP and value in {"(", ")", ","}):
                offset += 1
    return tuple(result)


def restore_fmt_regions(source: str, formatted: str) -> str:
    """Keep paired standalone fmt-disabled regions intact across dedents.

    Require identical nonblank payload lines and matching logical comment
    positions. Restore only the original region, not adjacent formatted code.
    Unpaired or nested directives are left alone.
    """
    if source == formatted or "# fmt: off" not in source:
        return formatted

    def regions(text: str) -> list[tuple[int, int]]:
        pairs = []
        opening = None
        for kind, value, start, _, line in tokenize.tokenize(
            _source(text), pygram.get_cython_grammar()
        ):
            if kind != token.COMMENT or line[: start[1]].strip():
                continue
            if value == "# fmt: off":
                if opening is not None:
                    return []
                opening = start[0] - 1
            elif value == "# fmt: on":
                if opening is None:
                    return []
                pairs.append((opening, start[0]))
                opening = None
        return pairs if opening is None else []

    old, new = regions(source), regions(formatted)
    if not old or len(old) != len(new):
        return formatted
    before, after = _comments(source), _comments(formatted)
    if len(before) != len(after) or any(
        a[:-1] != b[:-1] for a, b in zip(before, after)
    ):
        return formatted
    src_lines, dst_lines = source.split("\n"), formatted.split("\n")
    for (a, b), (c, d) in reversed(list(zip(old, new))):
        original, current = src_lines[a:b], dst_lines[c:d]
        if original[0] != current[0]:
            continue
        if (
            [line for line in original[1:-1] if line.strip()]
            != [line for line in current[1:-1] if line.strip()]
        ):
            continue
        dst_lines[c:d] = original
    return "\n".join(dst_lines)


def restore_comment_indentation(source: str, formatted: str) -> str:
    """Retain standalone comment indentation when logical anchors agree exactly.

    Only adjust comment-only lines identified by the tokenizer, never strings.
    A directive or changed comment anchor is left for the safety checker to reject.
    """
    if source == formatted or "#" not in source:
        return formatted
    before, after = _comments(source), _comments(formatted)
    if len(before) != len(after):
        return formatted
    changes = {
        i
        for i, (a, b) in enumerate(zip(before, after))
        if a[-1] != b[-1] and not a[1] and a[4] is None
    }
    if not changes:
        return formatted

    if any(a[:-1] != b[:-1] for a, b in zip(before, after)):
        # Statement offsets can change when harmless wrapping or optional
        # punctuation is removed. Require unique, identical token windows
        # before restoring ordinary comment indentation in that case.
        if any(a[:2] != b[:2] for a, b in zip(before, after)):
            return formatted
        if any(a != b for a, b in zip(before, after) if a[4] or b[4]):
            return formatted
        try:
            old_anchors = _comment_anchors(source)
            new_anchors = _comment_anchors(formatted)
        except ValueError:
            return formatted
        if len(old_anchors) != len(new_anchors) or any(
            a[:2] + a[3:] != b[:2] + b[3:] for a, b in zip(old_anchors, new_anchors)
        ):
            return formatted

    def locations(text: str):
        return [
            (start[0], line[: start[1]])
            for kind, _, start, _, line in tokenize.tokenize(
                _source(text), pygram.get_cython_grammar()
            )
            if kind == token.COMMENT
        ]

    old, new = locations(source), locations(formatted)
    lines = formatted.split("\n")
    for i in changes:
        row, prefix = new[i]
        if not lines[row - 1].startswith(prefix + "#"):
            return formatted
        lines[row - 1] = old[i][1] + lines[row - 1][len(prefix) :]
    return "\n".join(lines)


def _comment_token_offsets(source: str) -> tuple[int, ...]:
    """Count significant tokens preceding each comment, across statement splits.

    Used only with identical strict comment fingerprints and contextual ASTs.
    This prevents a statement split from disguising a relocated comment.
    """
    offsets = []
    offset = 0
    for kind, value, *_ in tokenize.tokenize(
        _source(source), pygram.get_cython_grammar()
    ):
        if kind == token.COMMENT:
            offsets.append(offset)
        elif kind not in {
            token.NEWLINE,
            token.NL,
            token.INDENT,
            token.DEDENT,
            token.ENDMARKER,
        } and not (kind == token.OP and value in {"(", ")", ",", ";"}):
            offset += 1
    return tuple(offsets)


def _comment_anchors(source: str) -> tuple:
    """Context anchors for ordinary comments when AST equivalence is established.

    A comment must retain its text, inline status, and a unique surrounding
    token window. Ignore wrapping punctuation and physical line breaks only.
    Directives retain the stricter original fingerprint.
    """
    tokens = []
    comments = []
    for kind, value, start, _end, line in tokenize.tokenize(
        _source(source), pygram.get_cython_grammar()
    ):
        if kind == token.COMMENT:
            content = value[1:].strip()
            if _DIRECTIVE.match(content):
                # Directives are checked separately with their strict fingerprint.
                continue
            inline = bool(line[: start[1]].strip())
            comments.append((
                content,
                inline,
                len(tokens),
                None if inline else len(line[: start[1]].expandtabs(8)),
            ))
        elif kind not in {
            token.NEWLINE,
            token.NL,
            token.INDENT,
            token.DEDENT,
            token.ENDMARKER,
        }:
            if kind == token.OP and value in {"(", ")", ",", ";"}:
                continue
            if kind == token.NUMBER:
                if re.fullmatch(r"0[xX][0-9a-fA-F_]+", value):
                    value = value.lower()
                else:
                    value = _float_spelling(value)
            if kind == token.STRING:
                # Normalize simple quote-only changes, not escape sequences or
                # f-strings. The complete AST must already agree.
                match = re.fullmatch(r"([rRuUbBcC]*)(['\"])([^'\"\\\n]*)\2", value)
                if match:
                    value = (match[1], match[3])
                else:
                    # A multiline literal with unchanged, unescaped contents
                    # can switch triple-quote delimiters too. Keep the prefix
                    # and delimiter length distinct from single-line strings.
                    match = re.fullmatch(r"([rRuUbB]*)(\"{3}|'{3})([^'\"\\]*)\2", value)
                    if match:
                        value = (match[1], 3, match[3])
            tokens.append((kind, value))
    # Index token positions once. Use the rarest token in each candidate
    # window to find occurrences, checking the complete window for equality.
    # This retains the exact uniqueness test without scanning the entire
    # token list for every comment.
    positions = defaultdict(list)
    for i, item in enumerate(tokens):
        positions[item].append(i)

    def unique(window: tuple) -> bool:
        if not window:
            return False
        pivot = min(range(len(window)), key=lambda i: len(positions[window[i]]))
        matches = 0
        for index in positions[window[pivot]]:
            start = index - pivot
            if start >= 0 and tuple(tokens[start : start + len(window)]) == window:
                matches += 1
                if matches > 1:
                    return False
        return matches == 1

    result = []
    for content, inline, index, indent in comments:
        for width in (12, 24, 48, 96):
            left = tuple(tokens[max(0, index - width) : index])
            right = tuple(tokens[index : index + width])
            window = left + right
            if unique(window):
                break
        else:
            raise ValueError("ambiguous comment anchor")
        result.append((content, inline, indent, left, right))
    return tuple(result)


def _scanner(source: str, *, pxd: bool = False, cpp: bool = False):
    from Cython.Compiler.Scanning import PyrexScanner, StringSourceDescriptor
    from Cython.Compiler.TreeFragment import StringParseContext

    name = "black_safety.pxd" if pxd else "black_safety.pyx"
    context = StringParseContext(name, cpp=cpp)
    descriptor = StringSourceDescriptor(name, source)
    descriptor.set_file_type_from_name(name)
    scope = context.find_module(name)
    scanner = PyrexScanner(
        StringIO(source),
        descriptor,
        source_encoding="UTF-8",
        scope=scope,
        context=context,
    )
    # Do not allow the parser to load includes or execute compile-time expressions.
    scanner.compile_time_eval = 0
    return scanner, name


def _optional_punctuation(source: str) -> set[tuple[int, int]]:
    """CST locations of optional punctuation in known syntax contexts.

    Cython's p_call_parse_args and p_c_arg_list permit these commas.
    Also allow trailing commas in ordinary list/set/dict displays and tuples
    that already have a separator. Never erase commas from singleton tuples,
    subscripts, C++ templates, pointer declarators, generator expressions, or
    parameter separators. Parenthesized imports may have a trailing comma;
    whole assignment RHS and if/elif expressions may have redundant grouping.
    """
    from black.parsing import lib2to3_parse
    from blib2to3 import pytree

    syms = pygram.cython_symbols
    tree = lib2to3_parse(source, cython=True)
    locations = set()
    # Only remove parentheses enclosing an entire assignment RHS or if/elif
    # condition. A tuple, generator, yield or named expression is not a
    # redundant grouping; keep those parentheses and all nested ones.
    for node in tree.pre_order():
        if node.type != syms.atom or len(node.children) != 3:
            continue
        left, inner, right = node.children
        if left.type != token.LPAR or right.type != token.RPAR:
            continue
        owner = node.parent
        previous = node.prev_sibling
        if owner is None or previous is None:
            continue
        assignment = (
            owner.type == syms.expr_stmt
            and previous.type == token.EQUAL
            and node.next_sibling is None
        )
        condition = (
            owner.type == syms.if_stmt
            and getattr(previous, "value", None) in {"if", "elif"}
            and node.next_sibling is not None
            and node.next_sibling.type == token.COLON
        )
        if not (assignment or condition):
            continue
        if inner.type not in {
            token.NAME,
            token.NUMBER,
            token.STRING,
            syms.cast,
            syms.power,
            syms.comparison,
            syms.test,
            syms.or_test,
            syms.and_test,
            syms.not_test,
            syms.expr,
            syms.xor_expr,
            syms.and_expr,
            syms.shift_expr,
            syms.arith_expr,
            syms.term,
            syms.factor,
        }:
            continue
        locations.update((leaf.lineno, leaf.column) for leaf in (left, right))
    for leaf in tree.leaves():
        if leaf.type != token.COMMA or leaf.next_sibling is not None:
            continue
        args = leaf.parent
        if args is None or args.parent is None:
            continue
        owner = args.parent
        if not owner.children or owner.children[-1].type not in {
            token.RPAR,
            token.RSQB,
            token.RBRACE,
        }:
            continue
        previous = leaf.prev_sibling
        if previous is None:
            continue
        preceding_leaf = list(previous.leaves())[-1]
        if preceding_leaf.value in {"*", "**", ".", "/"}:
            # A C argument with an unnamed pointer type (e.g. char *) is
            # different from a standalone Python * parameter separator.
            if not (
                args.type == syms.typedargslist
                and previous.type == syms.cdecl_atoms
                and preceding_leaf.value in {"*", "**"}
            ):
                continue
        if args.type == syms.typedargslist and owner.type == syms.parameters:
            if owner.parent is None or owner.parent.type not in {
                syms.funcdef,
                syms.cdef_tail,
                syms.tname,
                syms.cast,
            }:
                continue
            if (
                owner.next_sibling is not None
                and owner.next_sibling.type == syms.parameters
            ):
                continue
        elif args.type == syms.import_as_names and owner.type == syms.import_from:
            if args.prev_sibling is None or args.prev_sibling.type != token.LPAR:
                continue
        elif args.type == syms.arglist and owner.type == syms.trailer:
            # A call-like production inside a type may actually be a
            # declarator. Do not normalize punctuation in that context.
            ancestor = owner.parent
            unsafe = False
            while ancestor is not None:
                if ancestor.type in {
                    syms.cdecl_atoms,
                    syms.cdecl_trailer,
                    syms.cdecl_item,
                }:
                    unsafe = True
                    break
                ancestor = ancestor.parent
            if unsafe or any(
                isinstance(arg, pytree.Node)
                and arg.type == syms.argument
                and any(child.type == syms.comp_for for child in arg.children)
                for arg in args.children
            ):
                continue
        elif owner.type == syms.atom and args.type in {
            syms.testlist_gexp,
            syms.listmaker,
            syms.dictsetmaker,
        }:
            if any(
                child.type in {syms.comp_for, syms.old_comp_for}
                for child in args.children
            ):
                continue
            if (
                args.type == syms.testlist_gexp
                and sum(child.type == token.COMMA for child in args.children) < 2
            ):
                continue
            ancestor = owner.parent
            unsafe = False
            while ancestor is not None:
                if ancestor.type in {
                    syms.cdecl_atoms,
                    syms.cdecl_trailer,
                    syms.cdecl_item,
                }:
                    unsafe = True
                    break
                ancestor = ancestor.parent
            if unsafe:
                continue
        else:
            continue
        locations.add((leaf.lineno, leaf.column))
    return locations


def _float_spelling(value: str) -> str:
    """Normalize exact decimal float spellings without rounding."""
    if not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
        return value
    mantissa, sep, exponent = value.lower().partition("e")
    if mantissa.startswith("."):
        mantissa = "0" + mantissa
    if mantissa.endswith("."):
        mantissa += "0"
    return mantissa + sep + exponent


def _lexical_fingerprint(source: str, *, optional_commas: bool = False) -> tuple:
    """Compare actual Cython lexer tokens, including indentation and newlines.

    Simple literal quote changes are allowed only when the entire payload has
    no escapes other than identical newline, carriage return or tab escapes
    (or an exact NUL escape in an explicit bytes literal), and the prefix and delimiter length are unchanged. More complex
    quote/escape changes must be verified by an AST, not this fallback.
    """
    from Cython.Compiler import Errors

    skip = _optional_punctuation(source) if optional_commas else set()
    Errors.init_thread()
    with Errors.local_errors(ignore=True) as errors:
        scanner, _ = _scanner(source)
        raw = []
        while scanner.sy != "EOF":
            if (
                skip
                and scanner.sy in {",", "(", ")"}
                and scanner.position()[1:] in skip
            ):
                skip.remove(scanner.position()[1:])
            else:
                raw.append((scanner.sy, scanner.systring))
            scanner.next()
    if skip:
        raise ValueError("Cython scanner and CST punctuation positions disagree")
    if errors:
        raise ValueError(str(errors[0]))
    result = []
    i = 0
    while i < len(raw):
        kind, value = raw[i]
        if kind == "BEGIN_STRING":
            j = i + 1
            while j < len(raw) and (
                raw[j][0] == "CHARS"
                or (
                    raw[j][0] == "ESCAPE"
                    and (
                        raw[j][1] in {r"\r", r"\n", r"\t"}
                        or (raw[j][1] == r"\0" and value.rstrip("\"'").lower() == "b")
                    )
                )
            ):
                j += 1
            if j < len(raw) and raw[j][0] == "END_STRING":
                prefix = value.rstrip("\"'")
                delimiter = value[len(prefix) :]
                if delimiter in {"'", '"', "'''", '"""'} and all(
                    k == "ESCAPE" or "\\" not in v for k, v in raw[i + 1 : j]
                ):
                    result.append(
                        ("literal", prefix, len(delimiter), tuple(raw[i + 1 : j]))
                    )
                    i = j + 1
                    continue
        # A semicolon immediately before the logical end of a simple
        # statement does not separate statements. Keep interior semicolons.
        if (
            optional_commas
            and kind == ";"
            and i + 1 < len(raw)
            and raw[i + 1][0] == "NEWLINE"
        ):
            i += 1
            continue
        if kind == "INT" and re.fullmatch(r"0[xX][0-9a-fA-F_]+", value):
            value = value.lower()
        if kind == "FLOAT":
            value = _float_spelling(value)
        if kind != "commentline":
            result.append((kind, value))
        i += 1
    return tuple(result)


def _ast_fingerprint(source: str, *, pxd: bool = False, cpp: bool = False) -> tuple:
    from Cython.Compiler import Builtin, Errors, Parsing
    from Cython.Compiler.Nodes import Node, StatListNode
    from Cython.Compiler.PyrexTypes import CIntType, py_object_type
    from Cython.Compiler.Scanning import StringSourceDescriptor

    Errors.init_thread()
    with Errors.local_errors(ignore=True) as errors:
        scanner, name = _scanner(source, pxd=pxd, cpp=cpp)
        tree = Parsing.p_module(scanner, pxd, name, ctx=Parsing.Ctx())
    if errors:
        raise ValueError(str(errors[0]))

    builtin_types = {
        id(v): k
        for k, v in vars(Builtin).items()
        if type(v).__name__ in {"BuiltinObjectType", "BuiltinTypeConstructorObjectType"}
    }

    active: list[int] = []

    def literal_value(node: Node, key: str, value: Any) -> Any:
        if key != "value" or not isinstance(value, str):
            return value
        if type(node).__name__ == "IntNode" and re.fullmatch(
            r"0[xX][0-9a-fA-F_]+", value
        ):
            return value.lower()
        if type(node).__name__ == "FloatNode":
            return _float_spelling(value)
        return value

    def statements(node: StatListNode):
        # Nested plain statement lists group semicolon-separated statements;
        # they do not introduce a scope or control-flow boundary.
        for stmt in node.stats:
            if type(stmt) is StatListNode and set(vars(stmt)) <= {"pos", "stats"}:
                yield from statements(stmt)
            else:
                yield stmt

    def normalize(value: Any) -> Any:
        # Python class docstrings can produce a NameNode typed as the
        # compiler's canonical Python object type, even before analysis.
        if value is py_object_type:
            return ("python_object_type",)
        if id(value) in builtin_types:
            return ("builtin_type", builtin_types[id(value)])
        if isinstance(value, Node):
            if id(value) in active:
                return ("ancestor_reference", len(active) - active.index(id(value)))
            active.append(id(value))
            try:
                return (
                    type(value).__name__,
                    tuple(
                        (
                            key,
                            normalize(
                                list(statements(value))
                                if type(value) is StatListNode and key == "stats"
                                else literal_value(value, key, item)
                            ),
                        )
                        for key, item in sorted(vars(value).items())
                        if key not in {"pos", "scope"}
                        and not (
                            type(value).__name__ == "CPtrDeclaratorNode"
                            and key == "calling_convention"
                            and item == ""
                        )
                    ),
                )
            finally:
                active.pop()
        if (
            isinstance(value, tuple)
            and len(value) == 3
            and isinstance(value[0], StringSourceDescriptor)
            and all(type(i) is int for i in value[1:])
        ):
            return ("source_position",)
        if isinstance(value, (list, tuple)):
            return (type(value).__name__, tuple(map(normalize, value)))
        if isinstance(value, dict):
            return (
                "dict",
                tuple(sorted((normalize(k), normalize(v)) for k, v in value.items())),
            )
        if isinstance(value, (str, bytes)):
            return (type(value).__name__, value, getattr(value, "encoding", None))
        if value is None or type(value) in (bool, int, float, complex):
            return (type(value).__name__, value)
        if type(value) is CIntType:
            return ("CIntType", str(value))
        raise TypeError(f"Unsupported Cython AST value: {type(value).__name__}")

    return normalize(tree)


def fingerprint(source: str, *, pxd: bool = False, pxi: bool = False) -> tuple:
    """Return a tagged, conservative syntax and comment fingerprint."""
    source = _source(source)
    comments = _comments(source)
    lex = _lexical_fingerprint(source)
    if any(t[0] in _CONTEXTUAL for t in lex):
        return "lexical", lex, comments

    def ast_context(is_pxd: bool) -> tuple:
        # Try C mode first, then C++ mode for rvalue references and scoped enums.
        # The mode tag is compared as well as the tree.
        try:
            return False, _ast_fingerprint(source, pxd=is_pxd)
        except Exception as c_error:
            try:
                return True, _ast_fingerprint(source, pxd=is_pxd, cpp=True)
            except Exception:
                raise c_error

    if pxi:
        # An included file can be used from either implementation or declarations.
        # Require the same successful contexts and ASTs before and after formatting.
        contexts = []
        for is_pxd in (False, True):
            try:
                contexts.append((is_pxd, ast_context(is_pxd)))
            except Exception:
                continue
        if not contexts:
            return "lexical", lex, comments
        return "fragment", tuple(contexts), comments
    return "ast", ast_context(pxd), comments


def _contextual_ast(source: str, *, pxd: bool = False) -> tuple:
    """Compare a non-evaluated AST with exact top-level include/DEF markers.

    The compiler discards include/DEF nodes when compile_time_eval is false.
    Insert synthetic declarations for their token fingerprints to preserve
    their ordering and location. Only single-line top-level directives are
    supported. Conditional compilation is never evaluated or discarded.
    """
    from Cython.Compiler import Errors

    source = _source(source)
    lines = source.split("\n")
    markers = []
    Errors.init_thread()
    with Errors.local_errors(ignore=True) as errors:
        scanner, _ = _scanner(source, pxd=pxd)
        while scanner.sy != "EOF":
            if scanner.sy not in _CONTEXTUAL:
                scanner.next()
                continue
            if scanner.sy not in {"include", "DEF"}:
                raise ValueError(
                    "compile-time conditional requires lexical verification"
                )
            row, column = scanner.position()[1:]
            if column != 0:
                raise ValueError("nested contextual statement")
            kind = scanner.sy
            while scanner.sy not in {"NEWLINE", "EOF"}:
                if scanner.position()[1] != row:
                    raise ValueError("multiline contextual statement")
                scanner.next()
            if scanner.position()[1] != row:
                raise ValueError("multiline contextual statement")
            markers.append((row, kind))
    if errors or not markers:
        raise ValueError("cannot identify contextual statements")
    # Also verify that the original source parses without evaluating directives.
    original = _ast_fingerprint(source, pxd=pxd)
    for row, kind in markers:
        payload = _lexical_fingerprint(lines[row - 1])
        digest = hashlib.sha256(repr(payload).encode()).hexdigest()
        name = f"__black_context_{kind}_{digest}"
        if name in source:
            raise ValueError("synthetic declaration collision")
        lines[row - 1] = f"cdef int {name}"
    return original, _ast_fingerprint("\n".join(lines), pxd=pxd)


def assert_cython_equivalent(
    src: str, dst: str, *, pxd: bool = False, pxi: bool = False
) -> None:
    from black.parsing import ASTSafetyError, SourceASTParseError

    try:
        before = fingerprint(src, pxd=pxd, pxi=pxi)
    except Exception as exc:
        raise SourceASTParseError(
            f"Cannot verify Cython source in safe mode: {exc}. "
            "Install black[cython] (Cython 3.2.x)."
        ) from exc
    try:
        after = fingerprint(dst, pxd=pxd, pxi=pxi)
    except Exception as exc:
        raise ASTSafetyError(f"Cannot verify formatted Cython source: {exc}") from exc
    if before != after:

        def matching_comment_anchors() -> bool:
            directives_before = [
                (i, c) for i, c in enumerate(before[-1]) if c[4] is not None
            ]
            directives_after = [
                (i, c) for i, c in enumerate(after[-1]) if c[4] is not None
            ]
            return directives_before == directives_after and _comment_anchors(
                src
            ) == _comment_anchors(dst)

        if before[0] == after[0] == "lexical":
            if before[-1] == after[-1]:
                try:
                    if _lexical_fingerprint(
                        _source(src), optional_commas=True
                    ) == _lexical_fingerprint(_source(dst), optional_commas=True):
                        return
                except Exception:
                    # Failure to prove a narrower equivalence is a rejection.
                    pass
            if not pxi:
                try:
                    if _contextual_ast(src, pxd=pxd) == _contextual_ast(dst, pxd=pxd):
                        if (
                            before[-1] == after[-1]
                            and _comment_token_offsets(src)
                            == _comment_token_offsets(dst)
                        ) or matching_comment_anchors():
                            return
                except Exception:
                    pass
        if before[0] in {"ast", "fragment"} and before[:2] == after[:2]:
            try:
                if matching_comment_anchors():
                    return
            except ValueError:
                pass
        detail = "comment content or position" if before[-1] != after[-1] else "syntax"
        raise ASTSafetyError(
            f"Cython {detail} changed during formatting ({before[0]} check)"
        )
