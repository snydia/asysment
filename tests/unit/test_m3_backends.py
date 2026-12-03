"""Milestone 3 backend parity and the resource ceiling.

A full template run and a full mock run must produce byte-identical notes and
report files, and one full ten-turn copilot run must stay far below the 10 GB
system-memory requirement.
"""

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr
from unittest import mock

import m2support

_LIMIT_KIB = 10 * 1024 * 1024
_CALL_LIMIT_SECONDS = 15.0


def _run(out_dir, backend, mode="copilot", candidate="candidate_05"):
    env = dict(os.environ)
    env["INTERVIEWER_LLM_BACKEND"] = backend
    command = [
        sys.executable,
        "-m",
        "harness",
        "run",
        "--class",
        "copilot.py:Copilot",
        "--candidate",
        os.path.join(m2support.ROOT, "candidates", candidate),
        "--script",
        os.path.join(m2support.ROOT, "tests", "scripts", "ten_questions.json"),
        "--mode",
        mode,
        "--out",
        out_dir,
    ]
    return subprocess.run(
        command,
        cwd=m2support.ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def _read(path):
    with open(path, "rb") as handle:
        return handle.read()


class MockParityTest(unittest.TestCase):
    def test_mock_notes_and_report_match_template(self):
        root = tempfile.mkdtemp(prefix="m3-backends-")
        self.addCleanup(shutil.rmtree, root, True)
        template_dir = os.path.join(root, "template")
        mock_dir = os.path.join(root, "mock")
        template = _run(template_dir, "template")
        mock = _run(mock_dir, "mock")
        self.assertEqual(
            template.returncode, 0, template.stderr.decode("utf-8", "replace")[-2000:]
        )
        self.assertEqual(
            mock.returncode, 0, mock.stderr.decode("utf-8", "replace")[-2000:]
        )
        for name in ("notes.json", "report.json"):
            self.assertEqual(
                _read(os.path.join(template_dir, name)),
                _read(os.path.join(mock_dir, name)),
                name,
            )
        for folder in (template_dir, mock_dir):
            with open(os.path.join(folder, "validation.json"), encoding="utf-8") as handle:
                validation = json.load(handle)
            self.assertEqual(validation["problems"], [], folder)
            self.assertEqual(validation["warnings"], [], folder)


class ResourceCeilingTest(unittest.TestCase):
    def test_ten_turn_run_peak_rss_is_below_ten_gigabytes(self):
        root = tempfile.mkdtemp(prefix="m3-rss-")
        self.addCleanup(shutil.rmtree, root, True)
        out_dir = os.path.join(root, "run")
        time_file = os.path.join(root, "time.txt")
        env = dict(os.environ)
        env["INTERVIEWER_LLM_BACKEND"] = "template"
        command = [
            "/usr/bin/time",
            "-v",
            "-o",
            time_file,
            sys.executable,
            "-m",
            "harness",
            "run",
            "--class",
            "copilot.py:Copilot",
            "--candidate",
            os.path.join(m2support.ROOT, "candidates", "candidate_05"),
            "--script",
            os.path.join(m2support.ROOT, "tests", "scripts", "ten_questions.json"),
            "--mode",
            "copilot",
            "--out",
            out_dir,
        ]
        done = subprocess.run(
            command,
            cwd=m2support.ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(
            done.returncode, 0, done.stderr.decode("utf-8", "replace")[-2000:]
        )
        peak_kib = None
        with open(time_file, encoding="utf-8") as handle:
            for line in handle:
                if "Maximum resident set size" in line:
                    peak_kib = int(line.rsplit(":", 1)[1].strip())
        self.assertIsNotNone(peak_kib)
        self.assertLess(peak_kib, _LIMIT_KIB)
        with open(os.path.join(out_dir, "latency.json"), encoding="utf-8") as handle:
            latency = json.load(handle)
        maximum = max(
            entry["max_seconds"] for entry in latency["methods"].values()
        )
        self.assertLess(maximum, _CALL_LIMIT_SECONDS)
        with open(os.path.join(out_dir, "validation.json"), encoding="utf-8") as handle:
            validation = json.load(handle)
        self.assertEqual(validation["problems"], [])
        self.assertEqual(validation["warnings"], [])


class T4RuntimeHelperTest(unittest.TestCase):
    """The CPU-only host cannot run the GPU gates, but their pure helpers can be checked."""

    def test_flash_attn_env_override_then_runtime_then_default(self):
        from interviewer.llm import runtime as llm_runtime

        with mock.patch.dict(os.environ, {"INTERVIEWER_FLASH_ATTN": "1"}):
            self.assertTrue(llm_runtime.flash_attn_setting({"flash_attn": False}))
        with mock.patch.dict(os.environ, {"INTERVIEWER_FLASH_ATTN": "0"}):
            self.assertFalse(llm_runtime.flash_attn_setting({"flash_attn": True}))
        with mock.patch.dict(os.environ, {"INTERVIEWER_FLASH_ATTN": "yes"}):
            self.assertTrue(llm_runtime.flash_attn_setting({"flash_attn": True}))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(llm_runtime.flash_attn_setting(None))

    def test_load_dynamic_backends_calls_loader_and_swallows_failure(self):
        from interviewer.llm import runtime as llm_runtime

        root = tempfile.mkdtemp(prefix="m3-backends-load-")
        self.addCleanup(shutil.rmtree, root, True)
        lib = os.path.join(root, "lib")
        os.makedirs(lib)
        seen = []
        fake = types.SimpleNamespace(
            __file__=os.path.join(root, "__init__.py"),
            ggml_backend_load_all_from_path=lambda path: seen.append(path),
        )
        llm_runtime.load_dynamic_backends(fake)
        # The loader receives a filesystem-encoded bytes path (M5 fix).
        self.assertEqual(seen, [os.fsencode(lib)])

        def boom(_path):
            raise RuntimeError("missing cuda backend")

        fake.ggml_backend_load_all_from_path = boom
        llm_runtime.load_dynamic_backends(fake)
        llm_runtime.load_dynamic_backends(types.SimpleNamespace())

    def _t4(self):
        path = os.path.join(m2support.ROOT, "scripts", "t4_smoke_gate.py")
        spec = importlib.util.spec_from_file_location("t4_smoke_gate_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_token_ids_handles_missing_and_failing_tokenizer(self):
        module = self._t4()
        model = types.SimpleNamespace(tokenize=lambda data: [len(data), 7])
        self.assertEqual(module._token_ids(model, "abc"), [3, 7])
        self.assertIsNone(module._token_ids(types.SimpleNamespace(), "abc"))

        def boom(_data):
            raise ValueError("no tokenizer")

        self.assertIsNone(module._token_ids(types.SimpleNamespace(tokenize=boom), "abc"))

    def test_token_difference_reports_character_window_not_token_offset(self):
        module = self._t4()
        first = "a" * 100 + "X" + "b" * 100
        second = "a" * 100 + "Y" + "b" * 100
        model = types.SimpleNamespace(
            tokenize=lambda data: [1, 2, 99 if b"X" in data else 98, 3]
        )
        buffer = io.StringIO()
        with redirect_stderr(buffer):
            module._report_token_difference(model, first, second)
        text = buffer.getvalue()
        self.assertIn("greedy output differs at token 2", text)
        self.assertIn("X", text)
        self.assertIn("Y", text)
        self.assertIn("a" * 20, text.split("first_fragment=")[1][:80])


if __name__ == "__main__":
    unittest.main()
