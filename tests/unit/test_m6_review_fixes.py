"""Focused regression tests for the M6 code-review fixes.

Every test here pins one review finding against a small deterministic fixture:

1. the llama-mode merge can neither add credit nor store an invented quote;
2. requirement proof paths are not unconditional for design/generic/storage and
   SQL/ETL anchors need technology-specific evidence;
3. file ranking reads core files first, prefers core stems and follows relative
   imports, and every ranking weight is a registry constant;
4. a genuine answer about SQL placeholders is not treated as filler;
5. the fallback report keeps the compact heuristic table;
6. a commit anchor and a file-naming partial answer get honest follow-ups;
7. the claim checks reject a CDN library and an off-candidate model span, and
   keep the wallet evidence;
8. the T4 gate cannot verify prefix reuse from an all-zero logits row.
"""

import importlib.util
import os
import types
import unittest

import m2support
from interviewer.analysis import centrality
from interviewer.api import Session
from interviewer.brief import claim_checks
from interviewer.engine import followups, grader
from interviewer.evidence.model import Claim
from interviewer.heuristics import constant_value
from interviewer.report import requirement_evidence as rev
from interviewer.util.text import is_placeholder_answer


def requirement(text):
    return types.SimpleNamespace(id="r1", text=text, jd_quote=text)


def code_turn(answer, answer_key=("jsonl",), target_level=2):
    return types.SimpleNamespace(
        answer=answer,
        answer_key=answer_key,
        target_level=target_level,
        question="q",
        project="selfchat",
        area="understanding",
        anchor=None,
        requirement_ids=(),
    )


# -- 1. llama-model merge guard ------------------------------------------------


class MergeCannotAddCreditTest(unittest.TestCase):
    def test_a_zero_match_answer_cannot_be_raised_to_level_one(self):
        turn = code_turn("I am not sure about any of it.", ("jsonl",))
        template = grader.template_grade(turn, turn.answer)
        self.assertEqual(template["matched_keys"], 0)
        self.assertEqual(template["level_shown"], 0)
        merged = grader._merge(
            {"matched_keys": 1, "level_shown": 1}, template, None, 1, turn.answer
        )
        self.assertEqual(merged["matched_keys"], 0)
        self.assertEqual(merged["level_shown"], 0)
        self.assertEqual(merged["matched_key_points"], [])

    def test_a_placeholder_answer_cannot_be_raised_at_all(self):
        placeholder = "Placeholder answer 1. Replace this with what the candidate said."
        turn = code_turn(placeholder, ("placeholder",))
        template = grader.template_grade(turn, placeholder)
        merged = grader._merge(
            {"matched_keys": 1, "level_shown": 2}, template, None, 1, placeholder
        )
        self.assertEqual(merged["matched_keys"], 0)
        self.assertEqual(merged["level_shown"], 0)

    def test_a_model_lowered_count_cannot_desync_the_points(self):
        answer = "The store appends a jsonl line per note."
        turn = code_turn(answer, ("jsonl", "appends"))
        template = grader.template_grade(turn, answer)
        self.assertEqual(template["matched_keys"], 2)
        merged = grader._merge({"matched_keys": 0}, template, None, 2, answer)
        self.assertEqual(merged["matched_keys"], 2)
        self.assertEqual(len(merged["matched_key_points"]), merged["matched_keys"])

    def test_an_invented_quote_is_not_accepted(self):
        answer = "The store appends a jsonl line per note."
        turn = code_turn(answer, ("jsonl", "appends"))
        template = grader.template_grade(turn, answer)
        merged = grader._merge(
            {
                "quotes": [
                    "A fabricated sentence about jsonl that nobody said.",
                    "The store  appends a\njsonl line per note.",
                ]
            },
            template,
            None,
            2,
            answer,
        )
        normalized_answer = grader._one_line(answer)
        for quote in merged["quotes"]:
            self.assertIn(grader._one_line(quote), normalized_answer, quote)
        self.assertNotIn(
            "A fabricated sentence about jsonl that nobody said.", merged["quotes"]
        )
        self.assertEqual(len(merged["quotes"]), 1, merged["quotes"])

    def test_a_quote_without_the_raw_answer_is_rejected(self):
        answer = "The store appends a jsonl line per note."
        turn = code_turn(answer, ("jsonl",))
        template = grader.template_grade(turn, answer)
        merged = grader._merge(
            {"quotes": [answer]}, template, None, 1, None
        )
        # The raw answer was not supplied, so no model quote can be verified.
        self.assertEqual(merged["quotes"], template["quotes"])


# -- 2. requirement proof paths ------------------------------------------------


class RequirementProofTest(unittest.TestCase):
    DESIGN = "Design a clear architecture with trade-offs"

    def test_design_is_not_proven_by_an_unrelated_anchor(self):
        design = requirement(self.DESIGN)
        self.assertEqual(rev.rule_for(design).tag, "design")
        self.assertFalse(
            rev.anchor_proves(design, "pkg/store.py", "def load():\n    return {}\n")
        )
        self.assertTrue(
            rev.anchor_proves(design, "pkg/store.py", "class Store:\n    pass\n")
        )

    def test_docker_redis_and_cpp_are_not_proven_by_a_python_anchor(self):
        python_span = "def main():\n    return 0\n"
        for text in ("Docker: write a Dockerfile", "Redis caching", "Modern C++ and cmake"):
            with self.subTest(text=text):
                req = requirement(text)
                self.assertNotIn(rev.rule_for(req).tag, ("generic", "python"), text)
                self.assertFalse(rev.anchor_proves(req, "app/main.py", python_span))
        self.assertTrue(rev.anchor_proves(requirement("Docker deployment"), "Dockerfile", ""))
        self.assertTrue(rev.anchor_proves(requirement("Modern C++ and cmake"), "src/world.cpp", ""))
        self.assertTrue(
            rev.anchor_proves(
                requirement("Redis caching"), "app/cache.py", "cache.get(key)\n"
            )
        )

    def test_genuine_sqlite_evidence_still_proves_sql(self):
        sql = requirement("SQL: you can write queries with joins")
        self.assertTrue(
            rev.anchor_proves(
                sql,
                "parceltrack/db.py",
                "import sqlite3\n\nconn = sqlite3.connect(DB_PATH)\n",
            )
        )

    def test_a_bare_database_comment_does_not_prove_sql(self):
        sql = requirement("SQL: you can write queries with joins")
        for text in ("# database table schema\n", "# relational model\n"):
            with self.subTest(text=text):
                self.assertFalse(rev.anchor_proves(sql, "pkg/store.py", text))

    def test_etl_needs_more_than_a_load_call(self):
        etl = requirement("ETL pipelines: extract, transform and load")
        self.assertFalse(rev.anchor_proves(etl, "pkg/store.py", "data = store.load()\n"))
        self.assertFalse(rev.anchor_proves(etl, "pkg/run.py", "# pipeline\n"))
        self.assertTrue(
            rev.anchor_proves(etl, "etl/run.py", "extract(rows)\ntransform(rows)\nload(rows)\n")
        )

    def test_an_empty_commit_message_proves_no_version_control(self):
        git = requirement("Git commit discipline")
        self.assertFalse(rev.anchor_proves(git, "", ""))
        self.assertTrue(rev.anchor_proves(git, "", "fix: keep the note id stable"))
        self.assertTrue(rev.anchor_proves(git, ".gitignore", ""))

    def test_design_and_generic_attachment_need_their_own_terms(self):
        unrelated = {
            "paths": ["app/main.py"],
            "imports": [],
            "texts": {"app/main.py": "def main():\n    pass\n"},
        }
        self.assertFalse(rev.attachable(requirement(self.DESIGN), unrelated))
        with_design = {
            "paths": ["app/store.py"],
            "imports": [],
            "texts": {"app/store.py": "class Store:\n    pass\n"},
        }
        self.assertTrue(rev.attachable(requirement(self.DESIGN), with_design))
        self.assertFalse(rev.attachable(requirement("Clear communication"), unrelated))
        with_term = {
            "paths": ["docs_notes.py"],
            "imports": [],
            "texts": {"docs_notes.py": "# clear notes\n"},
        }
        self.assertTrue(rev.attachable(requirement("Clear communication"), with_term))

    def test_storage_attachment_needs_write_evidence(self):
        storage = requirement("Storage: append-only JSONL")
        self.assertFalse(
            rev.attachable(
                storage,
                {"paths": ["app/store.py"], "imports": [], "texts": {"app/store.py": "def load():\n    return []\n"}},
            )
        )
        self.assertTrue(
            rev.attachable(
                storage,
                {"paths": ["app/store.py"], "imports": [], "texts": {"app/store.py": "open(p, 'a').write(data)\n"}},
            )
        )


# -- 3. file ranking -----------------------------------------------------------


class ReadLimitTest(unittest.TestCase):
    def test_core_files_after_the_alphabetical_cut_are_still_read(self):
        # 85 demoted source files sort before the core file; the old slice of
        # the first 80 paths never reached it and reported zero branches.
        files = ["scripts/s%02d.py" % index for index in range(85)] + ["zzz/core.py"]
        _ranked, stats = centrality.analyse(files, read=lambda _path: "if x:\n    pass\n")
        self.assertGreater(stats["zzz/core.py"]["branches"], 0, stats["zzz/core.py"])
        self.assertFalse(stats["zzz/core.py"]["demoted"])
        self.assertGreater(centrality._READ_LIMIT, 0)


class ImportEdgeTest(unittest.TestCase):
    def test_a_demoted_stem_does_not_shadow_the_core_module(self):
        files = ["scripts/store.py", "src/store.py"]
        imports = [types.SimpleNamespace(path="app.py", module="import store")]
        _ranked, stats = centrality.analyse(files, imports=imports)
        self.assertEqual(stats["src/store.py"]["importers"], 1, stats)
        self.assertEqual(stats["scripts/store.py"]["importers"], 0, stats)

    def test_relative_imports_resolve_against_the_importing_folder(self):
        files = ["pkg/store.py", "pkg/cli.py"]
        imports = [types.SimpleNamespace(path="pkg/cli.py", module="from .store import load")]
        _ranked, stats = centrality.analyse(files, imports=imports)
        self.assertEqual(stats["pkg/store.py"]["importers"], 1, stats)

    def test_ranking_weights_are_registry_constants(self):
        pairs = (
            ("centrality_importer_weight", centrality._IMPORTER_WEIGHT),
            ("centrality_test_importer_weight", centrality._TEST_IMPORTER_WEIGHT),
            ("centrality_branch_weight", centrality._BRANCH_WEIGHT),
            ("centrality_churn_weight", centrality._CHURN_WEIGHT),
            ("centrality_line_weight", centrality._LINE_WEIGHT),
            ("centrality_demotion", centrality._DEMOTION),
            ("centrality_read_limit", centrality._READ_LIMIT),
            ("requirement_evidence_scan_limit", rev._SCAN_LIMIT),
        )
        for key, live in pairs:
            with self.subTest(key=key):
                self.assertIsNotNone(constant_value(key), key)
                self.assertEqual(live, constant_value(key), key)
        self.assertEqual(constant_value("centrality_importer_weight"), 2.0)
        self.assertEqual(constant_value("centrality_read_limit"), 80)
        self.assertEqual(constant_value("requirement_evidence_scan_limit"), 25)


# -- 4. placeholder detection --------------------------------------------------


class PlaceholderTest(unittest.TestCase):
    def test_a_sql_placeholder_answer_still_earns_its_keys(self):
        answer = (
            "I used parameterized queries with ? placeholders so the driver "
            "escapes every value."
        )
        self.assertFalse(is_placeholder_answer(answer))
        points = grader.matched_key_points(answer, ("parameterized", "placeholders"))
        self.assertEqual(len(points), 2, points)

    def test_an_html_placeholder_attribute_is_a_real_answer(self):
        answer = "The HTML placeholder attribute shows the hint text."
        self.assertFalse(is_placeholder_answer(answer))
        points = grader.matched_key_points(answer, ("placeholder", "attribute"))
        self.assertEqual(len(points), 2, points)

    def test_starter_kit_phrasing_is_still_a_placeholder(self):
        for text in (
            "Placeholder answer 1. Replace this with what the candidate said.",
            "replace this with what the candidate said",
            "lorem ipsum dolor sit amet",
            "<answer>",
            "xxx xxx xxx",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_placeholder_answer(text))


# -- 5. compact fallback report ------------------------------------------------


class FallbackReportTest(unittest.TestCase):
    def test_the_fallback_report_uses_the_compact_heuristic_table(self):
        report = Session()._fallback_report()
        self.assertEqual(report["verdict"], "Inconclusive")
        self.assertLessEqual(len(report["heuristics"]), 25, report["heuristics"])


# -- 6. follow-up wording ------------------------------------------------------


class FollowUpWordingTest(unittest.TestCase):
    def test_a_commit_anchor_asks_about_the_commit(self):
        turn = types.SimpleNamespace(
            answer="It changed how the parser reads the file.",
            anchor={"type": "commit", "repo": "selfchat", "commit": "abc1234def"},
        )
        text = followups.anchored_follow_up(turn)
        self.assertIn("commit `abc1234`", text)
        self.assertIn("that commit", text)
        self.assertNotIn("which branch in that range", text.lower())
        self.assertNotIn("lines", text.lower())

    def test_a_partial_answer_that_named_the_file_is_not_denied(self):
        turn = types.SimpleNamespace(
            answer="The selfchat/store.py file reads one line at a time.",
            anchor={
                "type": "code",
                "repo": "selfchat",
                "path": "selfchat/store.py",
                "start_line": 1,
                "end_line": 5,
            },
        )
        text = followups.anchored_follow_up(turn)
        self.assertIn("mentioned", text)
        self.assertNotIn("did not mention", text)
        self.assertIn("lines 1-5", text)

    def test_a_vague_answer_still_gets_the_missing_path_wording(self):
        turn = types.SimpleNamespace(
            answer="I do not remember.",
            anchor={
                "type": "code",
                "repo": "selfchat",
                "path": "selfchat/store.py",
                "start_line": 1,
                "end_line": 5,
            },
        )
        text = followups.anchored_follow_up(turn)
        self.assertIn("did not mention", text)
        self.assertIn("selfchat/store.py", text)
        self.assertIn("lines 1-5", text)


# -- 7. claim checks -----------------------------------------------------------


def canvas_facts(html):
    texts = {
        "index.html": html,
        "package.json": '{"type": "module", "scripts": {}}',
        "src/main.js": 'import { world } from "./world.js";\nconst ctx = document.getElementById("game");\n',
        "src/world.js": "export const world = {};\n",
    }
    files = list(texts)
    return {
        "repo": "tlawng-raft",
        "files": files,
        "file_lines": {path: max(1, texts[path].count("\n")) for path in files},
        "code_reader": lambda _repo, path: texts.get(path, ""),
        "ranked_files": files,
    }


CANVAS_CLAIM = Claim(
    project="Tlawng Raft",
    text="Built a 2D canvas game in plain JavaScript with no libraries",
    status="unverifiable",
    claim_type="implementation",
)


class CanvasLibraryTest(unittest.TestCase):
    def test_a_relative_script_page_still_verifies(self):
        html = (
            '<html><body><canvas id="game"></canvas>'
            '<script type="module" src="src/main.js"></script></body></html>'
        )
        result = claim_checks._check_canvas_game(
            CANVAS_CLAIM, canvas_facts(html), CANVAS_CLAIM.text.lower()
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.status, "verified")

    def test_a_cdn_script_contradicts_no_libraries(self):
        html = (
            '<html><body><canvas id="game"></canvas>'
            '<script src="https://cdn.example/x.js"></script>'
            '<script type="module" src="src/main.js"></script></body></html>'
        )
        result = claim_checks._check_canvas_game(
            CANVAS_CLAIM, canvas_facts(html), CANVAS_CLAIM.text.lower()
        )
        self.assertIsNone(result)


class WalletEvidenceTest(unittest.TestCase):
    def test_the_wallet_span_is_part_of_the_evidence(self):
        text = (
            "public boolean pay(int paise) { return true; }\n"
            "public boolean refund(int paise) { return true; }\n"
            "public boolean debit(int paise) { return true; }\n"
        )
        facts = {
            "repo": "wallet",
            "files": ["src/Wallet.java"],
            "file_lines": {"src/Wallet.java": 3},
            "code_reader": lambda _repo, _path: text,
            "ranked_files": ["src/Wallet.java"],
        }
        claim = Claim(
            project="Wallet",
            text="Wallet refunds in integer paise",
            status="unverifiable",
            claim_type="implementation",
        )
        result = claim_checks._check_wallet_refund(claim, facts, claim.text.lower())
        self.assertIsNotNone(result)
        self.assertEqual(result.status, "verified")
        self.assertEqual(len(result.evidence), 2, result.evidence)


def upgrade_facts():
    lines = [
        "import sqlite3",
        "",
        "def connect(path):",
        "    conn = sqlite3.connect(path)",
        "    return conn",
        "",
        "# helper",
        "",
        "OPEN = 'x'",
        "CLOSE = 'y'",
        "",
    ]
    text = "\n".join(lines)
    return {
        "repo": "parcel-tracker",
        "files": ["pkg/db.py"],
        "file_lines": {"pkg/db.py": len(lines)},
        "code_reader": lambda _repo, _path: text,
        "ranked_files": ["pkg/db.py"],
    }


class SpanOverlapTest(unittest.TestCase):
    def _upgrade(self, proposal):
        claims = (
            Claim(
                project="Parcel Tracker",
                text="The store writes one JSON object per line.",
                status="unverifiable",
                claim_type="implementation",
            ),
        )
        candidates = [
            {
                "index": 0,
                "text": claims[0].text,
                "spans": [{"path": "pkg/db.py", "start_line": 3, "end_line": 5, "text": "def connect"}],
            }
        ]
        return claim_checks._apply_proposals(claims, candidates, [proposal], upgrade_facts())[0]

    def test_a_proposal_on_an_offered_span_upgrades(self):
        claim = self._upgrade(
            {
                "claim_index": 0,
                "path": "pkg/db.py",
                "start_line": 3,
                "end_line": 4,
                "quote": "def connect(path):",
            }
        )
        self.assertEqual(claim.status, "verified")

    def test_a_proposal_outside_the_offered_spans_is_rejected(self):
        claim = self._upgrade(
            {
                "claim_index": 0,
                "path": "pkg/db.py",
                "start_line": 9,
                "end_line": 9,
                "quote": "OPEN = 'x'",
            }
        )
        self.assertEqual(claim.status, "unverifiable")


# -- 8. T4 gate zero logits ----------------------------------------------------


def t4_module():
    path = os.path.join(m2support.ROOT, "scripts", "t4_smoke_gate.py")
    spec = importlib.util.spec_from_file_location("t4_smoke_gate_review", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _UnfilledScoreMatrix(object):
    """A build that fills only score row 0; later rows stay all zero."""

    def __init__(self, texts=()):
        self.texts = list(texts)
        self.calls = 0
        self.n_tokens = 0
        self.scores = None
        self.cache = "installed"

    def tokenize(self, data):
        return list(data)

    def reset(self):
        self.n_tokens = 0
        self.scores = None

    def set_seed(self, seed):
        pass

    def set_cache(self, cache):
        self.cache = cache

    def eval(self, tokens):
        self.calls += 1
        self.n_tokens = 2
        self.scores = [[0.5, 1.5, 0.25, 0.75], [0.0, 0.0, 0.0, 0.0]]

    def create_completion(self, prompt, **kwargs):
        return {"choices": [{"text": "ready"}]}


class ZeroLogitsTest(unittest.TestCase):
    def setUp(self):
        self.module = t4_module()

    def test_an_all_zero_row_is_not_logits(self):
        model = _UnfilledScoreMatrix()
        model.n_tokens = 2
        model.scores = [[0.5, 1.5], [0.0, 0.0]]
        self.assertIsNone(self.module._last_logits(model))

    def test_the_filled_row_is_still_read(self):
        model = _UnfilledScoreMatrix()
        model.n_tokens = 1
        model.scores = [[0.5, 1.5, 3.0, 0.25]]
        self.assertEqual(self.module._last_logits(model), [0.5, 1.5, 3.0, 0.25])

    def test_zero_rows_are_unverified(self):
        zeros = [0.0, 0.0, 0.0, 0.0]
        self.assertIsNone(self.module._verify_next_token(zeros, zeros))
        self.assertIsNone(self.module._verify_next_token([0.1, 0.2], zeros))

    def test_prefix_reuse_is_withheld_on_unfilled_scores(self):
        model = _UnfilledScoreMatrix()
        values = self.module._measure_kv_reuse(model, "the river runs fast ", "ready")
        self.assertIsNotNone(values)
        self.assertIsNone(values["ratio"])
        self.assertFalse(values["verified"])


if __name__ == "__main__":
    unittest.main()
