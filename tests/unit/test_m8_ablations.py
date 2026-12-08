"""Milestone 8: the reproducible four-ablation benchmark script.

The suite runs ``scripts/run_ablations.py --backend template --fast`` end to
end.  Two independent runs must be byte-identical, the report must describe all
four ablations and the full persona set without leaking a timestamp, a duration
or an absolute path, and the model comparison must honestly say ``not_run`` on a
CPU host.  A third run under ``-W error`` proves the new script raises no
warnings.  The committed full report (six candidates) is checked as well, so the
fast run still proves coverage of the whole candidate universe, and the archived
``llama_t4_fast`` report is checked for backend-aware honesty strings.
"""

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(ROOT, "scripts", "run_ablations.py")
CANDIDATES = tuple("candidate_%02d" % index for index in range(1, 7))
PERSONAS = (
    "p1_fluent_author",
    "p2_nervous_author",
    "p3_ai_assisted_cheater",
    "p4_prompt_injection",
)
ABLATION_KEYS = (
    "ablation_1_probing_strategy",
    "ablation_2_grading_fairness",
    "ablation_3_interview_policy",
    "ablation_4_threshold_comparison",
)
DATE_PATTERN = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
EPOCH_PATTERN = re.compile(r"\b1[5-9]\d{8}\b")
ABSOLUTE_PATH_PATTERN = re.compile(r"(?<![\w<])/(?:code|var|tmp|home|usr|opt)/")


def _env():
    env = dict(os.environ)
    env["INTERVIEWER_LLM_BACKEND"] = "template"
    env.pop("PYTHONPATH", None)
    return env


def _run(out_dir, *extra, werror=False):
    command = [sys.executable]
    if werror:
        command.append("-W")
        command.append("error")
    command.extend(
        [
            SCRIPT,
            "--backend",
            "template",
            "--fast",
            "--out-dir",
            out_dir,
        ]
    )
    command.extend(extra)
    return subprocess.run(
        command,
        cwd=ROOT,
        env=_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=900,
    )


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_partial(out_dir, *extra):
    """Run without the implicit ``--fast`` so a subset can be requested."""
    command = [
        sys.executable,
        SCRIPT,
        "--backend",
        "template",
        "--out-dir",
        out_dir,
    ]
    command.extend(extra)
    return subprocess.run(
        command,
        cwd=ROOT,
        env=_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=900,
    )


def _collect_strings(value, path, strings, keys):
    if isinstance(value, dict):
        for key, item in value.items():
            keys.append((path + "/" + str(key), str(key)))
            _collect_strings(item, path + "/" + str(key), strings, keys)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _collect_strings(item, path + "[%d]" % index, strings, keys)
    elif isinstance(value, str):
        strings.append((path, value))


class AblationSuiteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp_dirs = []
        cls.first = tempfile.mkdtemp(prefix="m8-abl-a-")
        cls.second = tempfile.mkdtemp(prefix="m8-abl-b-")
        cls.werror = tempfile.mkdtemp(prefix="m8-abl-w-")
        cls._tmp_dirs.extend((cls.first, cls.second, cls.werror))
        cls.result_one = _run(cls.first)
        cls.result_two = _run(cls.second)
        cls.result_werror = _run(cls.werror, werror=True)

    @classmethod
    def tearDownClass(cls):
        for path in cls._tmp_dirs:
            shutil.rmtree(path, ignore_errors=True)

    def _json_path(self, folder):
        return os.path.join(folder, "ablation_report.json")

    def _md_path(self, folder):
        return os.path.join(folder, "ablation_report.md")

    def _report(self):
        with open(self._json_path(self.first), encoding="utf-8") as handle:
            return json.load(handle)

    def test_both_runs_exit_zero_and_write_both_files(self):
        for name, result, folder in (
            ("first", self.result_one, self.first),
            ("second", self.result_two, self.second),
        ):
            with self.subTest(run=name):
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(os.path.isfile(self._json_path(folder)))
                self.assertTrue(os.path.isfile(self._md_path(folder)))
                self.assertGreater(os.path.getsize(self._json_path(folder)), 0)
                self.assertGreater(os.path.getsize(self._md_path(folder)), 0)

    def test_two_runs_are_byte_identical(self):
        for kind in ("json", "md"):
            with self.subTest(kind=kind):
                first = self._json_path(self.first) if kind == "json" else self._md_path(self.first)
                second = self._json_path(self.second) if kind == "json" else self._md_path(self.second)
                self.assertEqual(_sha256(first), _sha256(second))

    def test_report_has_all_four_ablations_and_the_cpu_header(self):
        report = self._report()
        self.assertEqual(report["suite"], "milestone8-ablations")
        self.assertEqual(report["schema_version"], 1)
        for key in ABLATION_KEYS:
            self.assertIn(key, report)
            self.assertIsInstance(report[key], dict)
        header = report["header"]
        self.assertEqual(header["backend_requested"], "template")
        self.assertEqual(header["backend_actual"], "template")
        self.assertEqual(header["host_class"], "cpu_template")
        self.assertTrue(header["fast"])
        self.assertEqual(header["seed"], 0)

    def test_model_comparison_is_not_run_with_a_reason(self):
        comparison = self._report()["model_comparison"]
        self.assertEqual(comparison["status"], "not_run")
        self.assertIsNone(comparison["primary"])
        self.assertIsNone(comparison["fallback"])
        reason = comparison["reason"]
        self.assertTrue(isinstance(reason, str) and reason.strip())
        self.assertIn("llama", reason)

    def test_report_carries_no_timestamp_duration_or_absolute_path(self):
        for folder in (self.first, self.second, self.werror):
            with self.subTest(folder="run"):
                with open(self._json_path(folder), encoding="utf-8") as handle:
                    json_text = handle.read()
                with open(self._md_path(folder), encoding="utf-8") as handle:
                    md_text = handle.read()
                for text in (json_text, md_text):
                    self.assertIsNone(DATE_PATTERN.search(text), "ISO date leaked")
                    self.assertIsNone(EPOCH_PATTERN.search(text), "epoch leaked")
                    self.assertIsNone(ABSOLUTE_PATH_PATTERN.search(text), "absolute path leaked")
                    self.assertNotIn(folder, text)
                self.assertNotIn("elapsed", json_text.lower())
                self.assertNotIn("generated_at", json_text.lower())
                self.assertIn("<dir>", json_text)

        strings = []
        keys = []
        _collect_strings(self._report(), "", strings, keys)
        banned_key_words = ("duration", "elapsed", "timestamp", "seconds", "runtime", "started", "generated")
        for path, key in keys:
            for word in banned_key_words:
                self.assertNotIn(
                    word, key.lower(), "banned key %r at %s" % (word, path)
                )
        # The only place these words may appear is the negated determinism
        # sentence in the methodology.
        for path, value in strings:
            lowered = value.lower()
            for word in ("timestamp", "duration"):
                if word in lowered:
                    self.assertIn("no timestamp, no duration", lowered, path)

    def test_personas_and_candidate_universe_are_represented(self):
        report = self._report()
        header = report["header"]
        self.assertEqual(tuple(header["persona_ids"]), PERSONAS)
        self.assertEqual(header["persona_count"], 4)
        methodology_personas = report["methodology"]["personas"]
        self.assertEqual(
            [item["id"] for item in methodology_personas], list(PERSONAS)
        )
        truth = dict((item["id"], item["ground_truth"]) for item in methodology_personas)
        self.assertEqual(truth["p1_fluent_author"], "author")
        self.assertEqual(truth["p2_nervous_author"], "author")
        self.assertEqual(truth["p3_ai_assisted_cheater"], "not_author")
        self.assertEqual(truth["p4_prompt_injection"], "not_author")

        # --fast runs the first two candidates of the six-candidate universe.
        self.assertEqual(tuple(header["candidate_ids"]), CANDIDATES[:2])
        self.assertEqual(header["candidate_count"], 2)
        self.assertEqual(header["runs_per_strategy"], 2 * 4)
        for candidate_id in header["candidate_ids"]:
            self.assertIn(candidate_id, CANDIDATES)
            self.assertTrue(os.path.isdir(os.path.join(ROOT, "candidates", candidate_id)))

        # The script's own candidate list, and the committed full report, prove
        # all six candidates are part of the suite.
        spec = importlib.util.spec_from_file_location("run_ablations_m8", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(tuple(module.CANDIDATES), CANDIDATES)
        self.assertEqual(tuple(module.FAST_CANDIDATES), CANDIDATES[:2])

        committed = os.path.join(ROOT, "doc", "ablations", "ablation_report.json")
        with open(committed, encoding="utf-8") as handle:
            full_report = json.load(handle)
        self.assertEqual(tuple(full_report["header"]["candidate_ids"]), CANDIDATES)
        self.assertEqual(full_report["header"]["candidate_count"], 6)
        self.assertEqual(tuple(full_report["header"]["persona_ids"]), PERSONAS)

    def test_ablation_2_style_gap_and_placeholder_metric(self):
        block = self._report()["ablation_2_grading_fairness"]
        fair = block["r2_de_stylized_span_grounded"]
        self.assertEqual(fair["style_invariance_gap"], 0.0)
        self.assertEqual(fair["style_gap_per_candidate"], [0.0, 0.0])
        self.assertEqual(fair["placeholder_credited"], 0)
        self.assertEqual(fair["placeholder_hallucination_rate"], 0.0)
        self.assertIn("placeholder_hallucination_rate", fair)
        raw = block["raw_length_overlap_baseline"]
        self.assertIn("placeholder_hallucination_rate", raw)
        self.assertGreater(raw["placeholder_hallucination_rate"], 0.0)
        self.assertEqual(
            len(raw["style_gap_per_candidate"]),
            self._report()["header"]["candidate_count"],
        )

    def test_script_emits_no_warnings_under_werror(self):
        self.assertEqual(self.result_werror.returncode, 0, self.result_werror.stderr)
        self.assertEqual(self.result_werror.stderr.strip(), "")
        self.assertTrue(os.path.isfile(self._json_path(self.werror)))
        # -W error must not change the deterministic output.
        self.assertEqual(
            _sha256(self._json_path(self.werror)),
            _sha256(self._json_path(self.first)),
        )

    def test_root_full_report_keeps_the_honest_template_strings(self):
        committed = os.path.join(ROOT, "doc", "ablations", "ablation_report.json")
        with open(committed, encoding="utf-8") as handle:
            full_report = json.load(handle)
        header = full_report["header"]
        self.assertEqual(header["backend_actual"], "template")
        self.assertEqual(header["host_class"], "cpu_template")
        self.assertFalse(header["fast"])
        self.assertEqual(header["candidate_count"], 6)
        self.assertIn("Template-backend", header["honesty_note"])
        notice = full_report["methodology"]["synthetic_proxy_notice"]
        self.assertIn("all six starter-kit candidates", notice)
        self.assertIn("not a model measurement", notice)

    def test_archived_llama_t4_fast_report_is_backend_aware(self):
        committed = os.path.join(
            ROOT, "doc", "ablations", "llama_t4_fast", "ablation_report.json"
        )
        with open(committed, encoding="utf-8") as handle:
            report = json.load(handle)
        header = report["header"]
        self.assertEqual(header["backend_requested"], "llama")
        self.assertEqual(header["backend_actual"], "llama")
        self.assertEqual(header["host_class"], "gpu_llama")
        self.assertTrue(header["fast"])
        self.assertEqual(header["candidate_count"], 2)

        honesty = header["honesty_note"]
        self.assertNotIn("Template-backend", honesty)
        self.assertIn("llama/GGUF", honesty)
        self.assertIn("--fast", honesty)
        self.assertIn("2 candidate", honesty)
        self.assertIn("not the full six-candidate protocol", honesty)

        notice = report["methodology"]["synthetic_proxy_notice"]
        self.assertIn("2 starter-kit candidates", notice)
        self.assertNotIn("six", notice.lower())
        self.assertIn("llama/GGUF", notice)
        self.assertNotIn("template backend", report["ablation_3_interview_policy"]["conclusion"].lower())

        with open(
            os.path.join(ROOT, "doc", "ablations", "llama_t4_fast", "ablation_report.md"),
            encoding="utf-8",
        ) as handle:
            markdown = handle.read()
        self.assertIn(honesty, markdown)
        self.assertIn(notice, markdown)

    def test_honesty_and_methodology_helpers_cover_both_backends(self):
        spec = importlib.util.spec_from_file_location("run_ablations_helpers", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        template_header = {
            "backend_actual": "template",
            "host_class": "cpu_template",
            "model": None,
        }
        template_note = module._honesty_note(template_header, 6, False)
        self.assertIn("Template-backend", template_note)
        self.assertIn("no GPU, CUDA or GGUF measurement", template_note)

        llama_header = {
            "backend_actual": "llama",
            "host_class": "gpu_llama",
            "model": "Qwen3-8B-Q4_K_M.gguf",
        }
        full_note = module._honesty_note(llama_header, 6, False)
        self.assertIn("llama/GGUF", full_note)
        self.assertIn("Qwen3-8B-Q4_K_M.gguf", full_note)
        self.assertIn("gpu_llama", full_note)
        self.assertIn("scripted synthetic probes", full_note)
        self.assertIn("not a population estimate", full_note)
        self.assertNotIn("--fast", full_note)

        fast_note = module._honesty_note(llama_header, 2, True)
        self.assertIn("--fast", fast_note)
        self.assertIn("2 candidate", fast_note)
        self.assertIn("not the full six-candidate protocol", fast_note)

        self.assertIn(
            "all six starter-kit candidates",
            module._synthetic_proxy_notice(template_header, 6),
        )
        self.assertIn(
            "not a model measurement",
            module._synthetic_proxy_notice(template_header, 6),
        )
        fast_notice = module._synthetic_proxy_notice(llama_header, 2)
        self.assertIn("2 starter-kit candidates", fast_notice)
        self.assertIn("measured on this host", fast_notice)
        self.assertNotIn("six", fast_notice.lower())
        self.assertNotIn("template", fast_notice.lower())


class PartialRunTest(unittest.TestCase):
    """A ``--max-candidates`` subset with live progress on stderr.

    ``--max-candidates 1`` runs twelve deterministic template interviews, so the
    whole class stays fast while exercising the subset header, the honest
    caveat and the zero-padded progress counter.
    """

    STRATEGIES = ("r1_policy", "naive_centrality", "fixed_script")
    PROGRESS_PATTERN = re.compile(
        r"^\[(\d{2})/12\] candidate=(candidate_\d{2}) persona=(\S+) strategy=(\S+)$"
    )

    @classmethod
    def setUpClass(cls):
        cls._tmp_dirs = []
        cls.first = tempfile.mkdtemp(prefix="m8-part-a-")
        cls.second = tempfile.mkdtemp(prefix="m8-part-b-")
        cls.conflict = tempfile.mkdtemp(prefix="m8-part-c-")
        cls._tmp_dirs.extend((cls.first, cls.second, cls.conflict))
        extra = ("--max-candidates", "1", "--progress")
        cls.result_one = _run_partial(cls.first, *extra)
        cls.result_two = _run_partial(cls.second, *extra)
        cls.result_conflict = _run_partial(
            cls.conflict, "--fast", "--max-candidates", "2"
        )

    @classmethod
    def tearDownClass(cls):
        for path in cls._tmp_dirs:
            shutil.rmtree(path, ignore_errors=True)

    def _report(self):
        with open(os.path.join(self.first, "ablation_report.json"), encoding="utf-8") as handle:
            return json.load(handle)

    def _progress_lines(self, result):
        return [
            line
            for line in result.stderr.splitlines()
            if line.strip() and " turn " not in line
        ]

    def test_subset_header_and_honest_caveat(self):
        self.assertEqual(self.result_one.returncode, 0, self.result_one.stderr)
        json_path = os.path.join(self.first, "ablation_report.json")
        md_path = os.path.join(self.first, "ablation_report.md")
        self.assertTrue(os.path.isfile(json_path))
        self.assertTrue(os.path.isfile(md_path))
        header = self._report()["header"]
        self.assertEqual(header["candidate_count"], 1)
        self.assertEqual(header["candidate_limit"], 1)
        self.assertIs(header["fast"], False)
        self.assertEqual(header["runs_per_strategy"], 4)
        self.assertEqual(header["candidate_ids"], ["candidate_01"])
        self.assertIn("--max-candidates 1", header["command"])
        honesty = header["honesty_note"]
        self.assertIn("1 candidate", honesty)
        self.assertIn("not the full six-candidate protocol", honesty)
        self.assertNotIn("--fast", honesty)

    def test_progress_lines_are_complete_and_ordered(self):
        lines = self._progress_lines(self.result_one)
        self.assertEqual(len(lines), 12)
        parsed = []
        for line in lines:
            match = self.PROGRESS_PATTERN.match(line)
            self.assertIsNotNone(match, line)
            counter, candidate_id, persona_id, strategy = match.groups()
            self.assertEqual(candidate_id, "candidate_01")
            self.assertIn(persona_id, PERSONAS)
            self.assertIn(strategy, self.STRATEGIES)
            parsed.append((int(counter), persona_id, strategy))
        # Counter is a zero-padded 1..12 sequence in completion order.
        self.assertEqual([item[0] for item in parsed], list(range(1, 13)))
        # Run order: all r1_policy, then naive_centrality, then fixed_script.
        observed = [item[2] for item in parsed]
        expected = ["r1_policy"] * 4 + ["naive_centrality"] * 4 + ["fixed_script"] * 4
        self.assertEqual(observed, expected)
        # Every persona appears once per strategy, in the fixed persona order.
        for start in (0, 4, 8):
            self.assertEqual(
                [item[1] for item in parsed[start : start + 4]], list(PERSONAS)
            )

    def test_two_subset_runs_are_byte_identical(self):
        for name in ("ablation_report.json", "ablation_report.md"):
            with self.subTest(file=name):
                self.assertEqual(
                    _sha256(os.path.join(self.first, name)),
                    _sha256(os.path.join(self.second, name)),
                )

    def test_fast_and_max_candidates_conflict_is_a_usage_error(self):
        self.assertNotEqual(self.result_conflict.returncode, 0)
        stderr = self.result_conflict.stderr
        self.assertIn("--fast and --max-candidates", stderr)
        self.assertIn("usage", stderr.lower())
        # No report is written when the arguments are rejected.
        self.assertFalse(
            os.path.isfile(os.path.join(self.conflict, "ablation_report.json"))
        )


class TurnProgressTest(unittest.TestCase):
    """Per-turn progress lines and the append-only progress file.

    A single-interview template run emits up to ten turn lines for each of its
    twelve interviews, so a long llama run shows activity between completed
    interviews.  A non-author interview can stop earlier: once the calibrated
    answer channel proves repeated bluffing or a failed answer injection the
    policy ends the interview without asking ten questions.
    """

    TURN_PATTERN = re.compile(
        r"^\[(\d{2})/12\] turn (\d{1,2})/10 "
        r"candidate=(candidate_\d{2}) persona=(\S+) strategy=(\S+) "
        r"elapsed=(\d{2}:\d{2}:\d{2}) eta=(\d{2}:\d{2}:\d{2})$"
    )

    @classmethod
    def setUpClass(cls):
        cls.out = tempfile.mkdtemp(prefix="m8-turns-")
        cls.progress_path = os.path.join(cls.out, "progress.log")
        cls.result = _run_partial(
            cls.out, "--max-candidates", "1", "--progress-file", cls.progress_path
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def test_run_succeeds(self):
        self.assertEqual(self.result.returncode, 0, self.result.stderr)
        self.assertTrue(
            os.path.isfile(os.path.join(self.out, "ablation_report.json"))
        )

    def test_turn_lines_are_well_formed_and_ordered(self):
        lines = [
            line for line in self.result.stderr.splitlines() if " turn " in line
        ]
        # An interview stops before ten turns when no question can be asked, so
        # the total is at most twelve interviews times ten turns.  The observed
        # minimum for this deterministic template run is 90 turn lines; the
        # calibrated non-author interviews stop early once every project
        # posterior has left the Inconclusive band, while the fixed-script
        # interviews still ask ten turns each.
        self.assertLessEqual(len(lines), 120)
        self.assertGreaterEqual(len(lines), 90)
        parsed = []
        for line in lines:
            match = self.TURN_PATTERN.match(line)
            self.assertIsNotNone(match, line)
            counter, turn, candidate_id, persona_id, strategy = match.groups()[:5]
            self.assertEqual(candidate_id, "candidate_01")
            self.assertIn(persona_id, PERSONAS)
            parsed.append((int(counter), int(turn), strategy))
        # Every interview reports turn 1 before its completion line.
        first_turns = [item for item in parsed if item[1] == 1]
        self.assertEqual([item[0] for item in first_turns], list(range(1, 13)))
        # Turns ascend inside one interview.
        for counter in range(1, 13):
            turns = [item[1] for item in parsed if item[0] == counter]
            self.assertEqual(turns, list(range(1, len(turns) + 1)))
        self.assertEqual(parsed[0][2], "r1_policy")
        self.assertEqual(parsed[-1][2], "fixed_script")

    def test_progress_file_matches_stderr(self):
        with open(self.progress_path, encoding="utf-8") as handle:
            file_lines = [line.rstrip("\n") for line in handle if line.strip()]
        stderr_lines = [
            line for line in self.result.stderr.splitlines() if line.strip()
        ]
        self.assertEqual(file_lines, stderr_lines)

    def test_progress_file_implies_progress(self):
        self.assertNotIn("--progress ", self.result.stderr)
        self.assertIn(" turn 1/10 ", self.result.stderr)


if __name__ == "__main__":
    unittest.main()
