"""Milestone 6 focus tests: deep deterministic claim checks and the bounded LLM upgrade.

The real-candidate tests run the same ``start`` pipeline the harness uses, so
every upgraded claim is also resolved against ``main`` through the session's
evidence store.  The model test uses a fake ``llama`` backend and never touches
a GPU or the network.
"""

import types
import unittest

import m2support
from interviewer.brief.claim_checks import check_claim
from interviewer.brief.claims import extract_claims
from interviewer.llm import schemas
from interviewer.llm.runtime import _MAX_TOKENS

_SESSIONS = {}


def session_for(name):
    if name not in _SESSIONS:
        _SESSIONS[name] = m2support.new_session(m2support.candidate(name))[0]
    return _SESSIONS[name]


def project_named(session, name):
    return next(project for project in session.projects if project.name == name)


def claims_by_text(session, project_name):
    project = project_named(session, project_name)
    return project, dict((claim.text, claim) for claim in project.claims)


def one_claim(text, facts):
    project = types.SimpleNamespace(name="Example", bullets=["- " + text])
    claims = extract_claims(project, facts)
    assert len(claims) == 1, claims
    return claims[0]


class FakeLLM(object):
    def __init__(self, backend, answer):
        self.backend = backend
        self._answer = answer
        self.calls = 0
        self.last_payload = None

    def generate(self, kind, payload, deadline=None):
        self.calls += 1
        self.last_payload = payload
        if self.backend != "llama":
            raise AssertionError("generate must not be called in %s mode" % self.backend)
        return self._answer(payload)


class RealCandidateDeepChecksTest(unittest.TestCase):
    def test_candidate_01_four_claims_verify_with_resolving_code_spans(self):
        session = session_for("candidate_01")
        texts = []
        for project in session.projects:
            for claim in project.claims:
                texts.append(claim)
        wanted = (
            "Notes are stored in an append-only file with one JSON object per line",
            "added a Markdown export.",
            "Built a 2D canvas game in plain JavaScript with no libraries",
            "Used a fixed timestep of 1/60 second and a seeded random number generator",
        )
        seen = {}
        for claim in texts:
            for needle in wanted:
                if claim.text.startswith(needle):
                    seen[needle] = claim
        self.assertEqual(set(seen), set(wanted))
        for needle, claim in seen.items():
            self.assertEqual(claim.status, "verified", claim.text)
            code = [item for item in claim.evidence if item.kind == "code"]
            self.assertTrue(code, claim.text)
            for item in code:
                session.store.resolve(item.to_json())

    def test_candidate_01_spans_point_at_the_expected_files(self):
        session = session_for("candidate_01")
        paths = dict(
            (claim.text, [item.path for item in claim.evidence if item.kind == "code"])
            for project in session.projects
            for claim in project.claims
        )
        append = [text for text in paths if text.startswith("Notes are stored")][0]
        markdown = [text for text in paths if text.startswith("added a Markdown")][0]
        canvas = [text for text in paths if text.startswith("Built a 2D canvas")][0]
        timestep = [text for text in paths if text.startswith("Used a fixed timestep")][0]
        self.assertIn("selfchat/store.py", paths[append])
        self.assertIn("selfchat/export.py", paths[markdown])
        self.assertIn("index.html", paths[canvas])
        self.assertIn("src/config.js", paths[timestep])
        self.assertIn("src/rng.js", paths[timestep])

    def test_candidate_04_and_06_unmeasured_claims_stay_unverifiable(self):
        session = session_for("candidate_04")
        _project, claims = claims_by_text(session, "Jotter API")
        for needle in ("cut read latency", "JWT authentication", "deployed on Kubernetes"):
            claim = [item for text, item in claims.items() if needle in text][0]
            self.assertEqual(claim.status, "unverifiable", claim.text)
        session = session_for("candidate_06")
        _project, claims = claims_by_text(session, "emberkv")
        benchmark = [item for text, item in claims.items() if "3.6 million" in text][0]
        self.assertEqual(benchmark.status, "unverifiable")
        coverage = [item for text, item in claims.items() if "coverage" in text][0]
        self.assertEqual(coverage.status, "unverifiable")

    def test_unverifiable_count_bound_and_every_verified_claim_resolves(self):
        total = 0
        for name in ("candidate_01", "candidate_02", "candidate_03", "candidate_04", "candidate_05", "candidate_06"):
            session = session_for(name)
            for claim in session.claims:
                if claim.status == "unverifiable":
                    total += 1
                elif claim.status == "verified":
                    self.assertTrue(
                        any(item.kind == "code" for item in claim.evidence), claim.text
                    )
                    for item in claim.evidence:
                        if item.kind == "code":
                            session.store.resolve(item.to_json())
                else:
                    self.assertNotEqual(claim.status, "contradicted", claim.text)
        self.assertLessEqual(total, 20)


class FakeLLMUpgradeTest(unittest.TestCase):
    def _target(self):
        session = session_for("candidate_06")
        project = project_named(session, "emberkv")
        return project.facts_map

    def _candidate_claim(self):
        # Choosing a claim the deterministic checks deliberately leave alone.
        facts = self._target()
        text = "Uses an open-addressing hash table with tombstones."
        claim = one_claim(text, facts)
        self.assertEqual(claim.status, "unverifiable")
        return text, facts

    def test_valid_span_from_the_model_upgrades_to_verified(self):
        text, facts = self._candidate_claim()

        def answer(payload):
            item = payload["claims"][0]
            span = item["spans"][0]
            quote = next(
                line.strip() for line in span["text"].splitlines() if len(line.strip()) >= 12
            )
            return {
                "checks": [
                    {
                        "claim_index": item["index"],
                        "path": span["path"],
                        "start_line": span["start_line"],
                        "end_line": span["end_line"],
                        "quote": quote,
                    }
                ]
            }

        llm = FakeLLM("llama", answer)
        project = types.SimpleNamespace(name="Example", bullets=["- " + text])
        claims = extract_claims(project, facts, llm=llm, deadline=None)
        self.assertEqual(llm.calls, 1)
        self.assertEqual(claims[0].status, "verified")
        code = [item for item in claims[0].evidence if item.kind == "code"]
        self.assertTrue(code)
        self.assertEqual(code[0].path, llm.last_payload["claims"][0]["spans"][0]["path"])

    def test_invalid_quote_and_range_are_rejected(self):
        text, facts = self._candidate_claim()

        def answer(payload):
            item = payload["claims"][0]
            span = item["spans"][0]
            return {
                "checks": [
                    {
                        "claim_index": item["index"],
                        "path": span["path"],
                        "start_line": span["start_line"],
                        "end_line": span["end_line"],
                        "quote": "zzzz this quote is not present zzzz",
                    },
                    {
                        "claim_index": item["index"],
                        "path": span["path"],
                        "start_line": 0,
                        "end_line": span["end_line"],
                        "quote": "x" * 20,
                    },
                    {
                        "claim_index": item["index"],
                        "path": span["path"],
                        "start_line": span["start_line"],
                        "end_line": 10 ** 9,
                        "quote": "x" * 20,
                    },
                    {
                        "claim_index": item["index"],
                        "path": "not/a/real/file.py",
                        "start_line": 1,
                        "end_line": 1,
                        "quote": "x" * 20,
                    },
                ]
            }

        llm = FakeLLM("llama", answer)
        project = types.SimpleNamespace(name="Example", bullets=["- " + text])
        claims = extract_claims(project, facts, llm=llm, deadline=None)
        self.assertEqual(llm.calls, 1)
        self.assertEqual(claims[0].status, "unverifiable")
        self.assertFalse(any(item.kind == "code" for item in claims[0].evidence))

    def test_model_can_never_contradict(self):
        text, facts = self._candidate_claim()

        def answer(payload):
            return {"checks": [{"claim_index": payload["claims"][0]["index"], "status": "contradicted"}]}

        llm = FakeLLM("llama", answer)
        project = types.SimpleNamespace(name="Example", bullets=["- " + text])
        claims = extract_claims(project, facts, llm=llm, deadline=None)
        self.assertEqual(claims[0].status, "unverifiable")

    def test_template_mode_is_ignored_and_equivalent(self):
        text, facts = self._candidate_claim()
        plain = one_claim(text, facts)
        llm = FakeLLM("template", lambda payload: {})
        project = types.SimpleNamespace(name="Example", bullets=["- " + text])
        with_llm = extract_claims(project, facts, llm=llm, deadline=None)[0]
        self.assertEqual(llm.calls, 0)
        self.assertEqual(with_llm.status, plain.status)
        self.assertEqual(with_llm.check, plain.check)

    def test_claim_check_kind_is_fully_wired(self):
        self.assertIn("claim_check", schemas.CALL_SCHEMAS)
        self.assertGreater(_MAX_TOKENS.get("claim_check", 0), 0)


class CheckHelperTest(unittest.TestCase):
    def test_no_facts_means_no_deep_check(self):
        claim = one_claim("Built a 2D canvas game in plain JavaScript with no libraries.", None)
        self.assertEqual(claim.status, "unverifiable")
        self.assertIsNone(check_claim(claim, None))

    def test_unchecked_absence_stays_unverifiable(self):
        texts = {
            "index.html": '<canvas id="game"></canvas>\n<script src="src/app.js"></script>\n',
            "src/app.js": 'import pad from "left-pad";\n',
            "package.json": '{"type": "module", "dependencies": {"left-pad": "1.0.0"}}\n',
        }
        facts = {
            "repo": "example",
            "files": ["index.html", "src/app.js", "package.json"],
            "file_lines": {"index.html": 2, "src/app.js": 1, "package.json": 1},
            "ranked_files": ["src/app.js", "index.html", "package.json"],
            "code_reader": lambda repo, path: texts.get(path, ""),
        }
        claim = one_claim(
            "Built a 2D canvas game in plain JavaScript with no libraries.", facts
        )
        self.assertEqual(claim.status, "unverifiable")


if __name__ == "__main__":
    unittest.main()
