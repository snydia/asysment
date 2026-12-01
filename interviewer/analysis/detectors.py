"""Deterministic artifact detectors over a :class:`CodeIndex`."""

from ..evidence.model import ArtifactFact

_BUILD_FILES = (
    "package.json",
    "makefile",
    "pyproject.toml",
    "build.sh",
    "dockerfile",
    "requirements.txt",
    "setup.py",
    "pom.xml",
    "cmakelists.txt",
)

_STORAGE_WORDS = (
    "sqlite",
    "sqlite3",
    "postgres",
    "psycopg",
    "redis",
    "sqlalchemy",
    "json",
    "wal",
    "crc32",
    "file",
)
_HTTP_WORDS = ("http", "express", "httpserver", "urllib", "requests", "fetch", "router")
_CLI_WORDS = ("argparse", "sys.argv", "process.argv", "getopt", "commander", "main(")


def _has(index, words):
    for item in index.imports:
        lowered = item.module.lower()
        for word in words:
            if word in lowered:
                return item
    return None


def _extension_language(path):
    lowered = path.lower()
    for suffix, name in (
        (".py", "python"),
        (".js", "javascript"),
        (".jsx", "javascript"),
        (".ts", "typescript"),
        (".tsx", "typescript"),
        (".java", "java"),
        (".c", "c"),
        (".h", "c"),
        (".cpp", "cpp"),
        (".cc", "cpp"),
        (".hpp", "cpp"),
    ):
        if lowered.endswith(suffix):
            return name, suffix
    return None, None


def detect(code_index):
    """Return the artifact facts of one repository, sorted by (kind, path, line)."""
    facts = []
    for test in code_index.tests:
        facts.append(ArtifactFact("tests", test.path, test.line, test.name))
    storage = _has(code_index, _STORAGE_WORDS)
    if storage is not None:
        facts.append(ArtifactFact("storage", storage.path, storage.line, storage.module))
    http = _has(code_index, _HTTP_WORDS)
    if http is not None:
        facts.append(ArtifactFact("http_api", http.path, http.line, http.module))
    cli = _has(code_index, _CLI_WORDS)
    if cli is not None:
        facts.append(ArtifactFact("cli", cli.path, cli.line, cli.module))
    lowered_files = [path.lower() for path in code_index.files]
    for name in _BUILD_FILES:
        for path, lowered in zip(code_index.files, lowered_files):
            base = lowered.rsplit("/", 1)[-1]
            if base == name:
                facts.append(ArtifactFact("build_files", path, 1, name))
                break
    seen_languages = set()
    for path in code_index.files:
        language, suffix = _extension_language(path)
        if language is None or language in seen_languages:
            continue
        seen_languages.add(language)
        facts.append(ArtifactFact("language", path, 1, language))
    facts.sort(key=lambda item: (item.kind, item.path, item.line, item.detail))
    return facts


def requirement_hits(facts):
    """Map requirement types (``interviewer.ingest.jd``) to a boolean hit."""
    hits = set()
    for fact in facts:
        if fact.kind == "tests":
            hits.add("testing")
        elif fact.kind == "storage":
            hits.add("data_storage")
        elif fact.kind == "http_api":
            hits.add("http_api")
        elif fact.kind == "cli":
            hits.add("programming")
        elif fact.kind == "build_files":
            hits.add("design")
        elif fact.kind == "language":
            hits.add("language")
            hits.add("programming")
    return hits
