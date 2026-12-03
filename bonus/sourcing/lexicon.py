"""Deterministic vocabulary used by the bonus sourcing pipeline.

Everything here is a plain lookup table.  There is no model, no network call
and no randomness, so the same job description always yields the same terms.
"""

from __future__ import annotations

import re
from functools import lru_cache

# canonical term -> spelling variants that mean the same requirement.
# Keep this small and auditable; unknown technologies still surface as an
# explicit, lower-confidence match via the free text fallback in verify.py.
TECH_ALIASES: dict[str, tuple[str, ...]] = {
    "python": ("python", "django", "flask", "fastapi", "pandas", "numpy"),
    "javascript": ("javascript", "js", "node", "node.js", "nodejs", "npm", "express"),
    "typescript": ("typescript", "tsc", "ts"),
    "react": ("react", "reactjs", "react.js"),
    "vue": ("vue", "vuejs", "vue.js"),
    "nextjs": ("next.js", "nextjs"),
    "java": ("java", "spring", "spring boot", "maven", "gradle"),
    "kotlin": ("kotlin",),
    "scala": ("scala",),
    "c++": ("c++", "cpp", "cmake", "stl", "boost"),
    "c": ("c language", "ansi c"),
    "c#": ("c#", "csharp", ".net", "dotnet"),
    "go": ("go", "golang"),
    "rust": ("rust", "cargo"),
    "ruby": ("ruby", "rails", "ruby on rails"),
    "php": ("php", "laravel"),
    "swift": ("swift", "swiftui"),
    "sql": ("sql", "postgres", "postgresql", "mysql", "sqlite", "database"),
    "docker": ("docker", "dockerfile", "docker-compose", "containers"),
    "kubernetes": ("kubernetes", "k8s", "helm"),
    "aws": ("aws", "amazon web services", "s3", "ec2", "lambda", "dynamodb"),
    "gcp": ("gcp", "google cloud", "bigquery", "gke"),
    "azure": ("azure", "microsoft azure"),
    "terraform": ("terraform", "infrastructure as code", "iac"),
    "react_native": ("react native", "react-native"),
    "ml": ("machine learning", "deep learning", "pytorch", "tensorflow", "scikit-learn", "sklearn"),
    "data": ("data pipeline", "data pipelines", "etl", "airflow", "spark"),
    "rest": ("rest", "restful", "api", "apis", "http"),
    "graphql": ("graphql",),
    "grpc": ("grpc", "protobuf"),
    "testing": ("test", "tests", "testing", "unit test", "unit tests", "pytest", "junit", "jest"),
    "ci": ("ci", "continuous integration", "continuous delivery", "github actions", "gitlab ci", "jenkins"),
    "linux": ("linux", "unix", "shell", "bash"),
    "security": ("security", "secure coding", "authentication", "oauth", "cryptography"),
}

# Requirements that are still verifiable from a public profile, but not from a
# language name.  Each has a dedicated rule in verify.py.
SPECIAL_ALIASES: dict[str, tuple[str, ...]] = {
    "portfolio": (
        "open source",
        "open-source",
        "portfolio",
        "public repositories",
        "public repos",
        "github profile",
        "contributions",
        "side projects",
    ),
    "activity": ("active", "recent", "recently", "maintained", "currently maintained"),
}

ALL_ALIASES: dict[str, tuple[str, ...]] = {**TECH_ALIASES, **SPECIAL_ALIASES}

LANGUAGE_CANONICAL: dict[str, str] = {
    "python": "python",
    "javascript": "javascript",
    "typescript": "typescript",
    "java": "java",
    "kotlin": "kotlin",
    "scala": "scala",
    "c++": "c++",
    "c": "c",
    "c#": "c#",
    "go": "go",
    "rust": "rust",
    "ruby": "ruby",
    "php": "php",
    "swift": "swift",
    "sql": "sql",
    "shell": "linux",
    "html": "",
    "css": "",
    "vue": "vue",
}

# dependency name -> canonical term
DEPENDENCY_TERMS: dict[str, str] = {
    "django": "python",
    "flask": "python",
    "fastapi": "python",
    "pytest": "testing",
    "pandas": "python",
    "numpy": "python",
    "sqlalchemy": "sql",
    "psycopg2": "sql",
    "react": "react",
    "react-dom": "react",
    "vue": "vue",
    "next": "nextjs",
    "express": "javascript",
    "typescript": "typescript",
    "jest": "testing",
    "mocha": "testing",
    "spring-boot": "java",
    "junit": "testing",
    "kotlin-stdlib": "kotlin",
    "serde": "rust",
    "tokio": "rust",
    "boto3": "aws",
    "google-cloud-storage": "gcp",
    "azure-storage-blob": "azure",
    "docker": "docker",
    "kubernetes": "kubernetes",
    "graphql": "graphql",
    "grpc": "grpc",
    "torch": "ml",
    "tensorflow": "ml",
    "scikit-learn": "ml",
}

# manifest file -> canonical language/technology it implies
MANIFEST_TERMS: dict[str, str] = {
    "pyproject.toml": "python",
    "setup.py": "python",
    "setup.cfg": "python",
    "requirements.txt": "python",
    "pipfile": "python",
    "package.json": "javascript",
    "tsconfig.json": "typescript",
    "pom.xml": "java",
    "build.gradle": "java",
    "build.gradle.kts": "kotlin",
    "cargo.toml": "rust",
    "go.mod": "go",
    "cmakelists.txt": "c++",
    "makefile": "c++",
    "gemfile": "ruby",
    "composer.json": "php",
    "dockerfile": "docker",
    "docker-compose.yml": "docker",
    "docker-compose.yaml": "docker",
}

_TEST_PATH_RE = re.compile(
    r"(^|/)(tests?|__tests__|spec)(/|$)"
    r"|(^|/)test_[^/]+\.py$"
    r"|(^|/)[^/]+_test\.(py|go|rs)$"
    r"|(^|/)[^/]+\.(test|spec)\.(js|jsx|ts|tsx)$"
    r"|(^|/)[^/]*Test\.(java|kt|cs|scala)$",
    re.IGNORECASE,
)

_CI_PATH_RE = re.compile(
    r"(^|/)\.github/workflows/[^/]+$"
    r"|(^|/)\.gitlab-ci\.yml$"
    r"|(^|/)jenkinsfile$"
    r"|(^|/)\.travis\.yml$"
    r"|(^|/)azure-pipelines\.yml$",
    re.IGNORECASE,
)


def _boundary(alias: str) -> str:
    return r"(?<![A-Za-z0-9+#])" + re.escape(alias) + r"(?![A-Za-z0-9+#])"


@lru_cache(maxsize=None)
def _compiled(alias: str) -> re.Pattern[str]:
    return re.compile(_boundary(alias), re.IGNORECASE)


def contains_alias(text: str, alias: str) -> bool:
    """True when *alias* appears in *text* as a standalone token."""
    if not text:
        return False
    return _compiled(alias.lower()).search(text) is not None


def detect_terms(text: str) -> list[str]:
    """Return the sorted canonical terms mentioned in *text*."""
    found: set[str] = set()
    for canonical, aliases in ALL_ALIASES.items():
        for alias in aliases:
            if contains_alias(text, alias):
                found.add(canonical)
                break
    return sorted(found)


def canonical_language(language: str | None) -> str:
    if not language:
        return ""
    return LANGUAGE_CANONICAL.get(language.strip().lower(), "")


def dependency_term(dependency: str) -> str:
    return DEPENDENCY_TERMS.get(dependency.strip().lower(), "")


def manifest_term(path: str) -> str:
    name = path.rsplit("/", 1)[-1].strip().lower()
    return MANIFEST_TERMS.get(name, "")


def is_test_path(path: str) -> bool:
    return bool(_TEST_PATH_RE.search(path))


def is_ci_path(path: str) -> bool:
    return bool(_CI_PATH_RE.search(path))
