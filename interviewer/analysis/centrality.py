"""Core-file ranking for the question bank and the per-language fact map.

A repository's most informative file is the one the rest of the code imports
and the tests exercise, not the alphabetically first file.  The rank combines
import/call-graph centrality, branch density, git churn and size, then demotes
examples, scripts, tests, docs and generated files.  Everything here is a pure
function of the committed file list, so two runs rank identically.
"""

import math
import re

from ..heuristics import constant_value

_SOURCE_SUFFIXES = (
    ".py",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".java",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".go",
    ".rs",
)

_DEMOTED_SEGMENTS = (
    "test",
    "tests",
    "spec",
    "specs",
    "docs",
    "doc",
    "examples",
    "example",
    "samples",
    "sample",
    "scripts",
    "script",
    "tools",
    "vendor",
    "third_party",
    "generated",
    "build",
    "dist",
    "node_modules",
)
_DEMOTED_BASES = (
    "setup.py",
    "conftest.py",
    "__init__.py",
    "__main__.py",
    "index.js",
    "index.ts",
)

_LOGIC = re.compile(
    r"\b(?:if|elif|for|while|case|switch|catch|except|when)\b"
    r"|&&|\|\||\?[^:\n]*:",
    re.IGNORECASE,
)

_PY_FROM = re.compile(r"^\s*from\s+(\.+[A-Za-z_][\w.]*|[A-Za-z_][\w.]*)\s+import\b")
_PY_IMPORT = re.compile(r"^\s*import\s+([A-Za-z_][\w.,\s]*)")
_QUOTED_MODULE = re.compile(r"""(?:from\s+|require\s*\(\s*)['"]([^'"]+)['"]""")
_JAVA_IMPORT = re.compile(r"^\s*import\s+(?:static\s+)?([\w.]+)\s*;?")
_CPP_INCLUDE = re.compile(r"#include\s*[<\"]([^>\"]+)[>\"]")

_IMPORTER_WEIGHT = constant_value("centrality_importer_weight", 2.0)
_TEST_IMPORTER_WEIGHT = constant_value("centrality_test_importer_weight", 1.0)
_BRANCH_WEIGHT = constant_value("centrality_branch_weight", 0.6)
_CHURN_WEIGHT = constant_value("centrality_churn_weight", 0.8)
_LINE_WEIGHT = constant_value("centrality_line_weight", 0.05)
_DEMOTION = constant_value("centrality_demotion", 6.0)
_READ_LIMIT = constant_value("centrality_read_limit", 80)


def is_demoted(path):
    """True for a file that must not be the first thing the interview asks about."""
    if not path:
        return True
    lowered = path.replace("\\", "/").lower()
    base = lowered.rsplit("/", 1)[-1]
    if base in _DEMOTED_BASES:
        return True
    if base.startswith(("demo", "example", "sample", "test_", "conftest")):
        return True
    if base.endswith(("_test.py", "_test.js", ".test.js", ".spec.js", ".test.ts", ".d.ts")):
        return True
    segments = lowered.split("/")[:-1]
    if any(segment in _DEMOTED_SEGMENTS for segment in segments):
        return True
    if lowered.startswith("docs/") or lowered.startswith("doc/"):
        return True
    return False


def _is_source(path):
    return (path or "").lower().endswith(_SOURCE_SUFFIXES)


def _variants(path):
    """Every module spelling an import may use for one file path."""
    lowered = path.lower()
    base = lowered.rsplit("/", 1)[-1]
    stem = base
    for suffix in _SOURCE_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    folder = lowered.rsplit("/", 1)[0] if "/" in lowered else ""
    dotted_folder = folder.replace("/", ".") if folder else ""
    values = set()
    if stem:
        values.add(stem)
    if dotted_folder:
        values.add(dotted_folder + "." + stem)
    if folder:
        values.add(folder + "/" + stem)
    if base:
        values.add(base)
    if stem == "__init__" and dotted_folder:
        values.add(dotted_folder)
    return values


def _relative_module(module, source):
    """Resolve a leading-dot import (``from .store import x``) to a dotted path.

    Python's relative import is anchored on the importing file's package folder:
    one dot is that folder, each further dot is one package up.
    """
    text = module or ""
    if not text.startswith("."):
        return text
    dots = len(text) - len(text.lstrip("."))
    rest = text[dots:]
    folder = (source or "").rsplit("/", 1)[0] if "/" in (source or "") else ""
    parts = [piece for piece in folder.split("/") if piece]
    up = dots - 1
    if up > 0:
        parts = parts[: max(0, len(parts) - up)]
    if rest:
        parts.append(rest)
    return ".".join(parts)


def _module_tokens(module, source=""):
    """Import spellings carried by one :class:`ImportFact` module string."""
    text = module or ""
    tokens = []
    match = _PY_FROM.match(text)
    if match:
        tokens.append(_relative_module(match.group(1), source))
    match = _PY_IMPORT.match(text)
    if match:
        for piece in match.group(1).split(","):
            piece = piece.strip().split(" ")[0]
            if piece:
                tokens.append(piece)
    for quoted in _QUOTED_MODULE.findall(text):
        tokens.append(quoted)
    match = _JAVA_IMPORT.match(text)
    if match:
        tokens.append(match.group(1))
    match = _CPP_INCLUDE.search(text)
    if match:
        tokens.append(match.group(1))
    return tokens


def _normalise_token(token):
    value = token.strip().strip("'\"").replace("\\", "/")
    while value.startswith("./") or value.startswith("../"):
        value = value[2:] if value.startswith("./") else value[3:]
    if value.endswith("/"):
        value = value.rstrip("/")
    for suffix in _SOURCE_SUFFIXES:
        if value.lower().endswith(suffix):
            value = value[: -len(suffix)]
            break
    return value.replace("/", ".").strip(".").lower()


def _import_edges(files, imports):
    """Return ``{target: (importers, test_importers)}`` for the committed files."""
    lookup = {}
    # A bare stem (``store``) can name a core module and a demoted script; the
    # core file must win, so register non-demoted paths first and keep the
    # order deterministic instead of relying on set iteration.
    ordered = sorted(files, key=lambda path: (is_demoted(path), path))
    for path in ordered:
        for variant in _variants(path):
            if variant and variant not in lookup:
                lookup[variant] = path
    edges = {}
    for fact in imports or ():
        source = getattr(fact, "path", "")
        module = getattr(fact, "module", "")
        if not source or not module:
            continue
        for token in _module_tokens(module, source):
            key = _normalise_token(token)
            if not key:
                continue
            target = lookup.get(key)
            if target is None:
                continue
            if target == source:
                continue
            edges.setdefault(target, set()).add(source)
    return edges


def _branch_count(text):
    return len(_LOGIC.findall(text or "")) if text else 0


def _score(importers, test_importers, branches, churn, lines, demoted):
    score = (
        _IMPORTER_WEIGHT * importers
        + _TEST_IMPORTER_WEIGHT * test_importers
        + _BRANCH_WEIGHT * math.log1p(branches)
        + _CHURN_WEIGHT * math.log1p(churn)
        + _LINE_WEIGHT * math.log1p(lines)
    )
    if demoted:
        score -= _DEMOTION
    return round(score, 6)


def analyse(files, file_lines=None, imports=(), test_files=(), churn=None, read=None):
    """Return ``(ranked_paths, stats)`` with the core files first.

    ``read(path)`` returns the committed text of one file, ``churn`` maps a path
    to the number of commits that touched it.  A missing reader or churn map
    simply contributes zero to that factor, so the rank stays deterministic.
    """
    file_lines = dict(file_lines or {})
    churn = dict(churn or {})
    test_paths = set(test_files or ())
    paths = [path for path in files or () if isinstance(path, str)]
    edges = _import_edges(paths, imports)
    texts = {}
    if read is not None:
        # Filter to source files first and read core files before demoted ones,
        # so the read cap never hides the real core files of a large repository.
        readable = [path for path in paths if _is_source(path) and not is_demoted(path)]
        readable += [path for path in paths if _is_source(path) and is_demoted(path)]
        for path in readable[: int(_READ_LIMIT)]:
            try:
                text = read(path)
            except Exception:
                text = ""
            if isinstance(text, str):
                texts[path] = text
    stats = {}
    for path in paths:
        importers = edges.get(path, set())
        test_importers = sum(1 for source in importers if source in test_paths)
        branches = _branch_count(texts.get(path, ""))
        lines = int(file_lines.get(path) or 0)
        churn_count = int(churn.get(path) or 0)
        demoted = is_demoted(path)
        stats[path] = {
            "lines": lines,
            "commits": churn_count,
            "branches": branches,
            "importers": len(importers),
            "test_importers": test_importers,
            "demoted": demoted,
            "score": _score(
                len(importers), test_importers, branches, churn_count, lines, demoted
            ),
        }
    ranked = sorted(
        paths,
        # Demoted files always come after every core file, then by score.
        key=lambda path: (stats[path]["demoted"], -stats[path]["score"], path),
    )
    return ranked, stats


def rank_files(files, **kwargs):
    """``analyse`` without the stats map."""
    return analyse(files, **kwargs)[0]


def representative_by_language(ranked, languages):
    """Map ``language`` to the highest-ranked file with that suffix group.

    ``languages`` is a sequence of ``(language, suffixes)`` pairs.
    """
    result = {}
    for path in ranked or ():
        lowered = path.lower()
        for language, suffixes in languages:
            if language in result:
                continue
            if lowered.endswith(tuple(suffixes)):
                result[language] = path
    return result
