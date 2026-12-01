"""Tree-sitter code indexing with a regex line-outline fallback.

Languages: Python, JavaScript/TypeScript, Java and C/C++ (DESIGN section 4.4).
Per file: symbols with 1-based inclusive line ranges, imports, test cases,
branch count and comment spans.  When a grammar is missing, or when the parse
has errors in more than 20% of its nodes, a line-based outline is used instead.

Caps: 5,000 files per repository, 512 KiB per file, binary files skipped;
``node_modules/``, ``dist/``, ``build/``, ``*.min.js``, lock files and ``.git/``
are excluded.
"""

import re

from ..config import MAX_FILES_PER_REPO, MAX_FILE_BYTES, TREE_SITTER_ERROR_RATIO
from ..evidence.model import CodeIndex, ImportFact, Symbol, TestCase

_EXTENSION_LANGUAGE = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".c": "cpp",
    ".h": "cpp",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
}

_EXCLUDED_SEGMENTS = ("node_modules", "dist", "build", "target", ".git", "vendor")
_EXCLUDED_SUFFIXES = (".min.js", ".lock", "package-lock.json", "yarn.lock", "poetry.lock")
_BRANCH_TYPES = (
    "if_statement",
    "for_statement",
    "for_in_statement",
    "while_statement",
    "switch_statement",
    "catch_clause",
    "conditional_expression",
    "ternary_expression",
    "match_statement",
)

_PY_FUNC = re.compile(r"^(?:async[ \t]+)?def[ \t]+([A-Za-z_]\w*)[ \t]*\(")
_PY_CLASS = re.compile(r"^class[ \t]+([A-Za-z_]\w*)")
_JS_FUNC = re.compile(r"^(?:export[ \t]+)?(?:async[ \t]+)?function[ \t]+([A-Za-z_$][\w$]*)[ \t]*\(")
_JS_ARROW = re.compile(r"^(?:export[ \t]+)?(?:const|let|var)[ \t]+([A-Za-z_$][\w$]*)[ \t]*=[ \t]*(?:async[ \t]*)?\(")
_JS_TEST = re.compile(r"\b(?:test|it)[ \t]*\(")
_JAVA_CLASS = re.compile(r"\b(?:class|interface|enum)[ \t]+([A-Za-z_]\w*)")
_JAVA_TEST = re.compile(r"\bvoid[ \t]+(test\w*)[ \t]*\(")
_CPP_FUNC = re.compile(
    r"^(?:[A-Za-z_][\w:<>,*& \t]*[ \t*&])?([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)[ \t]*\("
)
_CPP_TEST = re.compile(r"^(?:static[ \t]+)?(?:void|int)[ \t]+(test\w*)[ \t]*\(")
_CPP_MACRO_TEST = re.compile(r"\b(TEST|TEST_F)[ \t]*\(")
_IMPORT_LINE = re.compile(r"^[ \t]*(?:import|from|using|#include|require|package)\b")


def _excluded(path):
    # Match a directory by whole path segment, so "distribution/x.py" or a file
    # named "rebuild.py" is not excluded.
    segments = path.lower().split("/")[:-1]
    if any(segment in _EXCLUDED_SEGMENTS for segment in segments):
        return True
    lowered = path.lower()
    if any(lowered.endswith(suffix) for suffix in _EXCLUDED_SUFFIXES):
        return True
    return False


def _language_for(path):
    lowered = path.lower()
    for extension, language in _EXTENSION_LANGUAGE.items():
        if lowered.endswith(extension):
            return language
    return None


_LANGUAGE_CACHE = {}


def _grammar(language):
    """Return a tree-sitter ``Language`` or ``None`` when it is unavailable."""
    if language in _LANGUAGE_CACHE:
        return _LANGUAGE_CACHE[language]
    value = None
    try:
        if language == "python":
            import tree_sitter_python as grammar

            value = grammar.language()
        elif language == "javascript":
            import tree_sitter_javascript as grammar

            value = grammar.language()
        elif language == "typescript":
            import tree_sitter_typescript as grammar

            value = grammar.language_typescript()
        elif language == "tsx":
            import tree_sitter_typescript as grammar

            value = grammar.language_tsx()
        elif language == "java":
            import tree_sitter_java as grammar

            value = grammar.language()
        elif language == "cpp":
            import tree_sitter_cpp as grammar

            value = grammar.language()
        if value is not None:
            from tree_sitter import Language

            value = Language(value)
    except Exception:
        value = None
    _LANGUAGE_CACHE[language] = value
    return value


def _walk(node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        children = current.children
        for index in range(len(children) - 1, -1, -1):
            stack.append(children[index])


def _text(source, node):
    try:
        return source[node.start_byte:node.end_byte].decode("utf-8", "replace")
    except Exception:
        return ""


def _node_name(source, node):
    try:
        named = node.child_by_field_name("name")
        if named is not None:
            return _text(source, named).strip()
    except Exception:
        pass
    for child in _walk(node):
        if child is node:
            continue
        if child.type in (
            "identifier",
            "field_identifier",
            "type_identifier",
            "property_identifier",
        ):
            return _text(source, child).strip()
        if child.start_point[0] > node.start_point[0] + 3:
            break
    return ""


def _error_ratio(root):
    total = 0
    errors = 0
    for node in _walk(root):
        total += 1
        if node.type == "ERROR" or node.is_missing:
            errors += 1
    if total == 0:
        return 0.0
    return float(errors) / total


def _symbols_from_tree(source, root, path, language):
    symbols = []
    for node in _walk(root):
        kind = None
        if language == "python":
            if node.type == "function_definition":
                kind = "function"
            elif node.type == "class_definition":
                kind = "class"
        elif language in ("javascript", "typescript", "tsx"):
            if node.type in ("function_declaration", "generator_function_declaration"):
                kind = "function"
            elif node.type == "method_definition":
                kind = "method"
            elif node.type in ("class_declaration", "class"):
                kind = "class"
        elif language == "java":
            if node.type == "method_declaration":
                kind = "method"
            elif node.type == "constructor_declaration":
                kind = "constructor"
            elif node.type in ("class_declaration", "interface_declaration", "enum_declaration"):
                kind = "class"
        elif language == "cpp":
            if node.type == "function_definition":
                kind = "function"
            elif node.type in ("class_specifier", "struct_specifier"):
                kind = "class"
        if kind is None:
            continue
        name = _node_name(source, node)
        if not name:
            continue
        symbols.append(
            Symbol(
                name=name,
                kind=kind,
                start_line=node.start_point[0] + 1,
                end_line=node.end_point[0] + 1,
                path=path,
            )
        )
    return symbols


def _imports_from_tree(source, root, path, language):
    imports = []
    wanted = {
        "python": ("import_statement", "import_from_statement"),
        "javascript": ("import_statement",),
        "typescript": ("import_statement",),
        "tsx": ("import_statement",),
        "java": ("import_declaration",),
        "cpp": ("preproc_include",),
    }.get(language, ())
    for node in _walk(root):
        if node.type in wanted:
            text = _text(source, node).strip().split("\n")[0]
            imports.append(ImportFact(module=text[:200], path=path, line=node.start_point[0] + 1))
        elif language in ("javascript", "typescript", "tsx") and node.type == "call_expression":
            function = node.child_by_field_name("function")
            if function is not None and _text(source, function).strip() == "require":
                text = _text(source, node).strip().split("\n")[0]
                imports.append(ImportFact(module=text[:200], path=path, line=node.start_point[0] + 1))
    return imports


def _tests_from_tree(source, root, path, language):
    tests = []
    if language == "python":
        for node in _walk(root):
            if node.type == "function_definition":
                name = _node_name(source, node)
                if name.startswith("test"):
                    tests.append(TestCase(name=name, path=path, line=node.start_point[0] + 1))
    elif language in ("javascript", "typescript", "tsx"):
        for node in _walk(root):
            if node.type != "call_expression":
                continue
            function = node.child_by_field_name("function")
            if function is None:
                continue
            name = _text(source, function).strip()
            if name in ("test", "it"):
                tests.append(TestCase(name=name, path=path, line=node.start_point[0] + 1))
    elif language == "java":
        is_test_file = "test" in [piece.lower() for piece in path.split("/")]
        for node in _walk(root):
            if node.type not in ("method_declaration", "constructor_declaration"):
                continue
            name = _node_name(source, node)
            annotated = _text(source, node).lstrip().startswith("@")
            if name.startswith("test") and (is_test_file or annotated):
                tests.append(TestCase(name=name, path=path, line=node.start_point[0] + 1))
    elif language == "cpp":
        for node in _walk(root):
            if node.type == "function_definition":
                # GoogleTest writes a case as a macro, and tree-sitter-cpp
                # parses TEST(...) / TEST_F(...) as a function definition.
                header = _text(source, node).split("{", 1)[0].strip()
                if re.match(r"(?:TEST|TEST_F)\s*\(", header):
                    tests.append(TestCase(name="TEST", path=path, line=node.start_point[0] + 1))
                    continue
                name = _node_name(source, node)
                if name.startswith("test"):
                    tests.append(TestCase(name=name, path=path, line=node.start_point[0] + 1))
            elif node.type == "call_expression":
                function = node.child_by_field_name("function")
                if function is not None and _text(source, function).strip() in ("TEST", "TEST_F"):
                    tests.append(TestCase(name="TEST", path=path, line=node.start_point[0] + 1))
    return tests


def _branches(root):
    count = 0
    for node in _walk(root):
        if node.type in _BRANCH_TYPES:
            count += 1
    return count


_COMMENT_TYPES = ("comment", "line_comment", "block_comment")


def _comments(source, root, path):
    spans = []
    for node in _walk(root):
        if node.type in _COMMENT_TYPES:
            spans.append((path, node.start_point[0] + 1, node.end_point[0] + 1))
    return spans


def _fallback(text, path, language):
    symbols = []
    imports = []
    tests = []
    branches = 0
    comments = []
    for index, line in enumerate(text.split("\n"), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if _IMPORT_LINE.match(line):
            imports.append(ImportFact(module=stripped[:200], path=path, line=index))
        if stripped.startswith("//") or stripped.startswith("#"):
            comments.append((path, index, index))
        if " if " in stripped or stripped.startswith("if ") or stripped.startswith("if("):
            branches += 1
        if language == "python":
            match = _PY_FUNC.match(stripped)
            if match:
                symbols.append(Symbol(match.group(1), "function", index, index, path))
                if match.group(1).startswith("test"):
                    tests.append(TestCase(match.group(1), path, index))
            match = _PY_CLASS.match(stripped)
            if match:
                symbols.append(Symbol(match.group(1), "class", index, index, path))
        elif language in ("javascript", "typescript", "tsx"):
            match = _JS_FUNC.match(stripped)
            if match:
                symbols.append(Symbol(match.group(1), "function", index, index, path))
            match = _JS_ARROW.match(stripped)
            if match:
                symbols.append(Symbol(match.group(1), "function", index, index, path))
            for _match in _JS_TEST.finditer(stripped):
                tests.append(TestCase("test", path, index))
        elif language == "java":
            match = _JAVA_CLASS.search(stripped)
            if match:
                symbols.append(Symbol(match.group(1), "class", index, index, path))
            if "test" in [piece.lower() for piece in path.split("/")]:
                match = _JAVA_TEST.search(stripped)
                if match:
                    symbols.append(Symbol(match.group(1), "method", index, index, path))
                    tests.append(TestCase(match.group(1), path, index))
        elif language == "cpp":
            match = _CPP_TEST.match(stripped)
            if match:
                symbols.append(Symbol(match.group(1), "function", index, index, path))
                tests.append(TestCase(match.group(1), path, index))
            elif _CPP_MACRO_TEST.search(stripped):
                tests.append(TestCase("TEST", path, index))
            else:
                match = _CPP_FUNC.match(stripped)
                if match and match.group(1) not in ("if", "for", "while", "switch", "return"):
                    symbols.append(Symbol(match.group(1), "function", index, index, path))
    return symbols, imports, tests, branches, comments


def index_repo(repo):
    """Index one repository's committed files on ``main``."""
    entries = [entry for entry in repo.ls_files() if entry.regular and not _excluded(entry.path)]
    entries.sort(key=lambda item: item.path)
    if len(entries) > MAX_FILES_PER_REPO:
        entries = entries[:MAX_FILES_PER_REPO]
    files = tuple(entry.path for entry in entries)
    symbols = []
    imports = []
    tests = []
    comment_spans = []
    branches = 0
    errors = False
    worst_ratio = 0.0
    language_counts = {}
    for entry in entries:
        size = getattr(entry, "size", None)
        if size is not None and size > MAX_FILE_BYTES:
            continue
        data = repo.show(entry.path)
        if data is None or len(data) > MAX_FILE_BYTES:
            continue
        if b"\0" in data[:1024]:
            continue
        language = _language_for(entry.path)
        if language is None:
            continue
        language_counts[language] = language_counts.get(language, 0) + 1
        source = data
        grammar = _grammar(language)
        used_tree = False
        if grammar is not None:
            try:
                from tree_sitter import Parser

                tree = Parser(grammar).parse(source)
                ratio = _error_ratio(tree.root_node)
                worst_ratio = max(worst_ratio, ratio)
                if not tree.root_node.has_error or ratio <= TREE_SITTER_ERROR_RATIO:
                    used_tree = True
                    symbols.extend(_symbols_from_tree(source, tree.root_node, entry.path, language))
                    imports.extend(_imports_from_tree(source, tree.root_node, entry.path, language))
                    tests.extend(_tests_from_tree(source, tree.root_node, entry.path, language))
                    branches += _branches(tree.root_node)
                    comment_spans.extend(_comments(source, tree.root_node, entry.path))
            except Exception:
                used_tree = False
        if not used_tree:
            errors = True
            fallback = _fallback(source.decode("utf-8", "replace"), entry.path, language)
            symbols.extend(fallback[0])
            imports.extend(fallback[1])
            tests.extend(fallback[2])
            branches += fallback[3]
            comment_spans.extend(fallback[4])
    symbols.sort(key=lambda item: (item.path, item.start_line, item.name))
    imports.sort(key=lambda item: (item.path, item.line, item.module))
    tests.sort(key=lambda item: (item.path, item.line, item.name))
    comment_spans.sort()
    languages = tuple(sorted(language_counts.items(), key=lambda item: (-item[1], item[0])))
    return CodeIndex(
        repo=getattr(repo, "name", ""),
        files=files,
        languages=languages,
        symbols=tuple(symbols),
        imports=tuple(imports),
        tests=tuple(tests),
        branch_count=branches,
        comment_spans=tuple(comment_spans),
        errors=errors,
        error_ratio=round(worst_ratio, 6),
    )
