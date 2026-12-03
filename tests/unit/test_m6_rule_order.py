"""Milestone 6 rule-order tests: one requirement family must not shadow another.

Three defects were observed on the sample set:

- the Docker rule matched ``^\\s*FROM\\s+\\S+`` case-insensitively, so Python's
  ``from pathlib import Path`` proved a Docker requirement on a Python-only
  repository;
- the Docker rule ran before the language rules and fired on the bare word
  ``containers``, so a ``C++17`` requirement resolved to ``docker`` with no
  attachable project instead of ``cpp``;
- the HTTP rule ran before the testing rule, so "unit tests or API tests" and
  "a README, or API documentation" resolved to ``http``.

Each test is a pure function of in-memory evidence, so it needs no candidate
bundle, no model backend and no network.
"""

import types
import unittest

from interviewer.report import requirement_evidence as rev

DOCKER = "Docker: you can write a Dockerfile for a service and run it locally."
CPP = (
    "C++17: you can write and read non-trivial C++ without a framework, and you "
    "understand ownership, object lifetimes and what the standard containers cost."
)
TESTING = "Automated testing: experience writing unit tests or API tests for your own code."
WRITING = "Clear written communication: commit messages, a README, or API documentation that another developer can follow."
HTTP_REQUIREMENT = (
    "REST APIs: you have designed endpoints yourself and can explain your choice "
    "of methods, status codes and request and reply formats."
)


def requirement(text):
    return types.SimpleNamespace(id="r1", text=text, jd_quote=text)


def evidence(paths=(), imports=(), texts=None):
    return {"paths": list(paths), "imports": list(imports), "texts": dict(texts or {})}


class DockerFromTest(unittest.TestCase):
    """A Dockerfile proves Docker; Python's ``from`` line never does."""

    def test_a_python_import_is_not_a_dockerfile_from_line(self):
        docker = requirement(DOCKER)
        self.assertEqual(rev.rule_for(docker).tag, "docker")
        for text in (
            "from pathlib import Path\n",
            "import os\nfrom pkg.store import load\n",
            "FROM pkg import store\n",
        ):
            with self.subTest(text=text):
                self.assertFalse(rev.anchor_proves(docker, "jotter/config.py", text))
        self.assertEqual(rev.rule_for(docker).tag, "docker")

    def test_a_dockerfile_or_compose_anchor_proves_docker(self):
        docker = requirement(DOCKER)
        for path in ("Dockerfile", "deploy/Dockerfile", "docker-compose.yml", "app/Dockerfile.dev"):
            with self.subTest(path=path):
                self.assertTrue(rev.anchor_proves(docker, path, ""))
        self.assertTrue(rev.anchor_proves(docker, "Dockerfile", "FROM python:3.11-slim\n"))

    def test_container_keywords_stay_case_insensitive(self):
        docker = requirement(DOCKER)
        for text in (
            "Shipped the service in DOCKER",
            "Deployed on Kubernetes",
            "KUBERNETES manifests with kubectl",
            "a docker-compose stack",
        ):
            with self.subTest(text=text):
                self.assertTrue(rev.anchor_proves(docker, "", text))

    def test_a_python_only_repository_does_not_attach_docker(self):
        docker = requirement(DOCKER)
        python_only = evidence(
            paths=["logtally/parser.py", "logtally/stats.py"],
            texts={"logtally/parser.py": "import re\nfrom pathlib import Path\n"},
        )
        self.assertFalse(rev.attachable(docker, python_only))

    def test_a_repository_with_a_dockerfile_attaches_docker(self):
        docker = requirement(DOCKER)
        containerised = evidence(
            paths=["Dockerfile", ".dockerignore", "jotter/app.py"],
            texts={"jotter/app.py": "import os\n"},
        )
        self.assertTrue(rev.attachable(docker, containerised))


class LanguageRuleOrderTest(unittest.TestCase):
    """Language rules run before ``docker`` and ``http``."""

    def test_a_cpp_standard_number_resolves_to_cpp(self):
        for text in (CPP, "C++17", "Modern C++20 and cmake", "cpp modules", "C plus plus"):
            with self.subTest(text=text):
                self.assertEqual(rev.rule_for(requirement(text)).tag, "cpp")

    def test_standard_containers_alone_is_not_a_docker_requirement(self):
        text = "Data structures: you understand what the standard containers cost."
        self.assertNotEqual(rev.rule_for(requirement(text)).tag, "docker")
        text = "Container classes with object lifetimes."
        self.assertNotEqual(rev.rule_for(requirement(text)).tag, "docker")

    def test_language_rules_precede_docker(self):
        self.assertEqual(
            rev.rule_for(requirement("C++ in containers with Docker")).tag, "cpp"
        )
        self.assertEqual(
            rev.rule_for(requirement("Java services deployed on Kubernetes")).tag, "java"
        )

    def test_cpp_attaches_to_a_cpp_repository(self):
        cpp = requirement(CPP)
        cpp_repo = evidence(
            paths=["src/store.cpp", "src/store.hpp", "tests/test_store.cpp"],
            texts={"src/store.cpp": "int main() { return 0; }\n"},
        )
        self.assertTrue(rev.attachable(cpp, cpp_repo))
        python_repo = evidence(
            paths=["logtally/parser.py"],
            texts={"logtally/parser.py": "import re\n"},
        )
        self.assertFalse(rev.attachable(cpp, python_repo))


class TestingBeforeHttpTest(unittest.TestCase):
    """A testing or writing requirement resolves to its own family."""

    def test_a_testing_requirement_resolves_to_testing(self):
        self.assertEqual(rev.rule_for(requirement(TESTING)).tag, "testing")
        self.assertEqual(
            rev.rule_for(requirement("Testing: you write automated tests.")).tag, "testing"
        )

    def test_api_documentation_is_a_writing_requirement(self):
        self.assertEqual(rev.rule_for(requirement(WRITING)).tag, "version_control")
        self.assertNotEqual(rev.rule_for(requirement("Public API design")).tag, "http")

    def test_a_genuine_http_requirement_still_resolves_to_http(self):
        for text in (
            HTTP_REQUIREMENT,
            "Build and debug a small HTTP service without a framework.",
            "Design a REST API.",
            "Support API endpoints and status codes.",
            "You have run an API server in production.",
        ):
            with self.subTest(text=text):
                self.assertEqual(rev.rule_for(requirement(text)).tag, "http")

    def test_an_http_requirement_still_attaches_to_a_server(self):
        http = requirement(HTTP_REQUIREMENT)
        server = evidence(
            paths=["jotter/app.py"],
            texts={"jotter/app.py": "@app.get('/items')\ndef items():\n    return []\n"},
        )
        self.assertTrue(rev.attachable(http, server))


if __name__ == "__main__":
    unittest.main()
