"""Milestone 7 R2: de-stylised atomic propositions in the template grader.

The grader must score technical content, not fluency: filler/hedge/persuasion
words are removed from the canonical form only, every proposition keeps a
verbatim quote so the evidence gate still applies, and a nervous or broken
English answer must score exactly like its fluent equivalent.  Evolution and
debugging claims are cross-checked against the anchored commit patch, but the
check may only drop unsupported claims; it must never invent a contradiction.
"""

import os
import shutil
import tempfile
import unittest

import m2support
import m3help

from interviewer.engine import belief as engine_belief
from interviewer.engine import grader
from interviewer.evidence.store import EvidenceStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

FLUENT_SHORT = (
    "The parser keeps an LRU cache keyed by token id because repeated lookups "
    "dominated the profile. It evicts the least recently used entry when the "
    "cache exceeds 4096 slots so memory stays bounded. The cache is cleared on "
    "every reload because stale entries break incremental parsing of large files."
)

NERVOUS_SHORT = (
    "um the parser keeps an LRU cache keyed by token id because like repeated "
    "lookups dominated the profile. i think it evicts the least recently used "
    "entry when the cache exceeds 4096 slots basically so memory stays bounded. "
    "honestly the cache is cleared on every reload because stale entries break "
    "incremental parsing of large files."
)

FLUENT_LONG = FLUENT_SHORT + (
    " A background worker refreshes the cache keys after each successful "
    "lexical pass and records the hit rate."
)

NERVOUS_LONG = NERVOUS_SHORT + (
    " you know a background worker refreshes the cache keys after each successful "
    "lexical pass and records the hit rate."
)


def _repo():
    folder = tempfile.mkdtemp(prefix="m7-grader-repo-")
    m2support.git(folder, ["init", "-b", "main"])
    m2support.git(folder, ["config", "user.email", "test@example.com"])
    m2support.git(folder, ["config", "user.name", "Test"])
    return folder


def _commit(folder, message, files):
    for path, content in files.items():
        full = os.path.join(folder, path)
        parent = os.path.dirname(full)
        if parent and not os.path.isdir(parent):
            os.makedirs(parent)
        with open(full, "w", encoding="utf-8") as handle:
            handle.write(content)
        m2support.git(folder, ["add", path])
    m2support.git(folder, ["commit", "-m", message])


def _graded(answer, answer_key, target=2, anchor=None):
    turn = m3help.turn(answer, answer_key=answer_key, target=target, anchor=anchor)
    return turn, grader.template_grade(turn, answer)


# ---------------------------------------------------------------------------
# destylize / gate_propositions
# ---------------------------------------------------------------------------

class DestylizeTest(unittest.TestCase):
    ANSWER = (
        "Um, so basically I think the parser keeps a token cache, and honestly "
        "it evicts entries when the cache is full."
    )
    FILLERS = ("um", "basically", "i think", "honestly")

    def test_fillers_are_removed_and_technical_content_is_kept(self):
        propositions = grader.destylize(self.ANSWER)
        self.assertTrue(propositions)
        canonical = " ".join(prop.canonical for prop in propositions)
        for filler in self.FILLERS:
            self.assertNotIn(filler, canonical, filler)
        for token in ("parser", "cache", "evicts"):
            self.assertIn(token, canonical, token)

    def test_every_answer_quote_is_a_verbatim_substring(self):
        answers = (
            self.ANSWER,
            FLUENT_LONG,
            NERVOUS_LONG,
            "The retry loop backs off, and it fails after three attempts.",
        )
        for answer in answers:
            normalized = grader._one_line(answer)
            for proposition in grader.destylize(answer):
                self.assertTrue(proposition.answer_quote, answer)
                self.assertIn(proposition.answer_quote, normalized, answer)
                self.assertLessEqual(
                    len(proposition.answer_quote.split(" ")),
                    grader._QUOTE_WORDS,
                    proposition.answer_quote,
                )

    def test_gate_rejects_a_tampered_quote(self):
        good = grader.Proposition(
            canonical="parser keeps a token cache",
            answer_quote="parser keeps a token cache",
            kind="claim",
            tokens=("parser", "token", "cache"),
        )
        tampered = grader.Proposition(
            canonical="parser keeps a token cache",
            answer_quote="parser never keeps a token cache",
            kind="claim",
            tokens=("parser", "token", "cache"),
        )
        answer = "The parser keeps a token cache."
        self.assertEqual(grader.gate_propositions(answer, [good]), [good])
        self.assertEqual(grader.gate_propositions(answer, [tampered]), [])

    def test_destylized_propositions_pass_their_own_gate(self):
        propositions = grader.destylize(FLUENT_LONG)
        self.assertTrue(propositions)
        self.assertEqual(
            grader.gate_propositions(FLUENT_LONG, propositions), propositions
        )


# ---------------------------------------------------------------------------
# Style invariance
# ---------------------------------------------------------------------------

class StyleInvarianceTest(unittest.TestCase):
    KEYS = ("parser", "cache", "evicts", "slots")

    def _assert_invariant(self, nervous, fluent, keys, target):
        _turn_n, nervous_grade = _graded(nervous, keys, target=target)
        _turn_f, fluent_grade = _graded(fluent, keys, target=target)
        self.assertEqual(nervous_grade["matched_keys"], fluent_grade["matched_keys"])
        self.assertEqual(nervous_grade["level_shown"], fluent_grade["level_shown"])
        self.assertEqual(nervous_grade["consistency"], fluent_grade["consistency"])
        self.assertEqual(nervous_grade["outcome"], fluent_grade["outcome"])
        self.assertEqual(
            [p["canonical"] for p in nervous_grade["propositions"]],
            [p["canonical"] for p in fluent_grade["propositions"]],
        )
        # Gap 0: the measured score difference is exactly zero.
        self.assertEqual(
            nervous_grade["matched_keys"] - fluent_grade["matched_keys"],
            0,
        )
        self.assertEqual(
            nervous_grade["level_shown"] - fluent_grade["level_shown"],
            0,
        )
        self.assertEqual(
            grader.technical_words(nervous), grader.technical_words(fluent)
        )
        return nervous_grade

    def test_nervous_and_fluent_answers_score_identically(self):
        grade = self._assert_invariant(
            NERVOUS_SHORT, FLUENT_SHORT, self.KEYS[:3], target=3
        )
        self.assertGreaterEqual(len(grader.technical_words(FLUENT_SHORT)), 40)
        self.assertLess(len(grader.technical_words(FLUENT_SHORT)), 60)
        self.assertEqual(grade["level_shown"], 3)

    def test_long_answer_crosses_the_sixty_word_threshold_identically(self):
        grade = self._assert_invariant(
            NERVOUS_LONG, FLUENT_LONG, self.KEYS, target=3
        )
        self.assertGreaterEqual(len(grader.technical_words(FLUENT_LONG)), 60)
        self.assertEqual(grade["level_shown"], 4)


# ---------------------------------------------------------------------------
# Placeholder / empty answers
# ---------------------------------------------------------------------------

class EmptyPropositionTest(unittest.TestCase):
    def test_placeholder_answer_yields_no_propositions(self):
        turn = m3help.turn(
            "your answer here", answer_key=("parser", "cache", "evicts")
        )
        grade = grader.template_grade(turn, "your answer here")
        self.assertEqual(grade["propositions"], [])
        self.assertEqual(grade["matched_keys"], 0)
        self.assertEqual(grade["level_shown"], 0)

    def test_empty_answer_yields_no_propositions(self):
        turn = m3help.turn("", answer_key=("parser", "cache", "evicts"))
        grade = grader.template_grade(turn, "")
        self.assertEqual(grade["propositions"], [])
        self.assertEqual(grade["outcome"], engine_belief.FAIL)


# ---------------------------------------------------------------------------
# Commit cross-check
# ---------------------------------------------------------------------------

class CommitCrossCheckTest(unittest.TestCase):
    CORE = (
        "def parse_packet(payload):\n"
        "    header = payload[:4]\n"
        "    return header\n"
    )
    SUPPORTED = (
        "I added the parse_packet function that reads a header from each payload."
    )
    UNSUPPORTED = (
        "I added the retry loop with exponential backoff for the network client."
    )

    def setUp(self):
        self.folder = _repo()
        self.addCleanup(shutil.rmtree, self.folder, True)
        _commit(
            self.folder,
            "Add packet parser",
            {"README.md": "Demo.\n", "core.py": self.CORE},
        )
        self.sha = m2support.git_sha(self.folder, "main")
        self.store = EvidenceStore(
            {"demo": self.folder}, resume_text="", jd_text=""
        )
        self.anchor = {"type": "commit", "repo": "demo", "commit": self.sha}

    def _turn(self, answer):
        return m3help.turn(answer, answer_key=(), anchor=self.anchor)

    def test_unsupported_evolution_claim_is_dropped_with_verified_false(self):
        turn = self._turn(self.UNSUPPORTED)
        propositions = grader.gate_propositions(
            self.UNSUPPORTED, grader.destylize(self.UNSUPPORTED)
        )
        self.assertTrue(propositions)
        checked = grader._cross_check_commit(
            propositions, turn, self.store, "demo"
        )
        self.assertEqual(checked[0]["kind"], "evolution")
        self.assertIs(checked[0]["commit_supported"], False)
        self.assertIs(checked[0]["verified"], False)

        grade = grader.template_grade(
            turn, self.UNSUPPORTED, store=self.store, repo="demo"
        )
        self.assertEqual(grade["propositions"], [])
        # The cross-check never invents a contradiction.
        self.assertNotEqual(grade["consistency"], "contradicts_code")

    def test_matching_evolution_claim_is_kept_with_verified_true(self):
        turn = self._turn(self.SUPPORTED)
        grade = grader.template_grade(
            turn, self.SUPPORTED, store=self.store, repo="demo"
        )
        self.assertTrue(grade["propositions"])
        self.assertEqual(grade["propositions"][0]["kind"], "evolution")
        self.assertIs(grade["propositions"][0]["commit_supported"], True)
        self.assertIs(grade["propositions"][0]["verified"], True)

    def test_cross_check_degrades_to_none_without_a_store(self):
        turn = self._turn(self.UNSUPPORTED)
        propositions = grader.gate_propositions(
            self.UNSUPPORTED, grader.destylize(self.UNSUPPORTED)
        )
        checked = grader._cross_check_commit(propositions, turn, None, None)
        self.assertIsNone(checked[0]["commit_supported"])
        self.assertIs(checked[0]["verified"], True)

        grade = grader.template_grade(turn, self.UNSUPPORTED)
        self.assertTrue(grade["propositions"])
        self.assertIsNone(grade["propositions"][0]["commit_supported"])

    def test_cross_check_is_cached_per_commit(self):
        turn = self._turn(self.SUPPORTED)
        grader._PATCH_CACHE.clear()
        first = grader.template_grade(
            turn, self.SUPPORTED, store=self.store, repo="demo"
        )
        second = grader.template_grade(
            turn, self.SUPPORTED, store=self.store, repo="demo"
        )
        self.assertEqual(first["propositions"], second["propositions"])
        self.assertIn((self.folder, self.sha), grader._PATCH_CACHE)

    def test_the_grade_records_the_turns_answer_key_vocabulary(self):
        turn = m3help.turn(
            answer=FLUENT_SHORT, answer_key=("lru_cache", "token_id")
        )
        grade = grader.template_grade(turn, turn.answer)
        self.assertEqual(grade["answer_key"], ("lru_cache", "token_id"))

    def test_the_model_merge_path_keeps_the_answer_key(self):
        turn = m3help.turn(
            answer=FLUENT_SHORT, answer_key=("lru_cache", "token_id")
        )
        template = grader.template_grade(turn, turn.answer)
        merged = grader._merge(
            {}, template, {}, 2, turn.answer, ("lru_cache", "token_id")
        )
        self.assertEqual(merged["answer_key"], ("lru_cache", "token_id"))


if __name__ == "__main__":
    unittest.main()
