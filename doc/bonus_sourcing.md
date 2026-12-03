# Bonus: isolated candidate sourcing (Milestone 5, optional)

This document describes `bonus/sourcing/`, an optional feature that is
deliberately separate from the interview harness. Nothing in `interviewer/`,
`harness/`, `ranking/`, `scripts/` or `copilot.py` imports it, and the package
imports nothing from those paths. It is a sourcing and screening aid, not a
hiring decision.

The goal, taken from the bonus task, is: given a job description, refuse it
when it is too vague; otherwise extract must-have and good-to-have
requirements, search public developer profiles and repositories, and verify
each candidate's public repositories against those requirements.

```
job description
      |
      v
[1] gate + extract   bonus/sourcing/jd.py, lexicon.py
      | refused -> normal JSON {"status": "refused", "reason": ...} (exit 0)
      v
[2] search users     GitHubClient.search_users  -> GET /search/users
      |
      v
[3] list repos       GitHubClient.list_repos    -> GET /users/{login}/repos
      |
      v
[4] verify           verify.py: per-requirement evidence with locators
      |
      v
[5] rank + explain   pipeline.py: must coverage, nice coverage, rank_key
```

## 1. Commands

```bash
# extract or refuse (normal result either way)
python3 -m bonus.sourcing.cli jd --jd job.md --json

# offline: deterministic local fixture, no network
python3 -m bonus.sourcing.cli source --jd job.md \
  --offline bonus/sourcing/fixtures/pool.json --limit 5 --json

# online: public GitHub REST API; uses GITHUB_TOKEN when present
python3 -m bonus.sourcing.cli source --jd job.md --limit 5 --json

# verify one public profile
python3 -m bonus.sourcing.cli verify --jd job.md --profile candidate.json --json
python3 -m bonus.sourcing.cli verify --jd job.md \
  --offline bonus/sourcing/fixtures/pool.json --login orion-python --json
```

Exit codes: `0` normal result (including a documented refusal), `2` bad input,
`3` the GitHub rate limit stopped the run early. A refusal is never an
exception.

## 2. Vagueness gate

`jd.analyze()` is deterministic (no LLM, no randomness). In order, it refuses
with an explicit reason and `"signals"` entry:

| Signal | Trigger |
| --- | --- |
| `too_short` | fewer than 25 words; not enough text to extract requirements |
| `generic_adjectives_only` | only personality words (rockstar, ninja, passionate, team player, ...) and no concrete technology |
| `no_concrete_skills` | no term from the audited technology lexicon |
| `no_role_scope` | no role title, responsibility or experience statement |

A refusal looks like `{"status": "refused", "reason": "Refused: ..."}`.

## 3. Requirement extraction

- Markdown headings and short label lines are classified as must-have
  (`Required`, `Requirements`, `Must have`, `Qualifications`, ...) or
  good-to-have (`Nice to have`, `Preferred`, `Bonus`, `Desirable`, ...).
- Inside a section, item-level modality wins: "a plus", "preferred" makes an
  item good-to-have even in a Required section; "must", "required",
  "essential" makes it must-have.
- A neutral item defaults to must-have and is tagged `modality: "default"`;
  the tag makes the heuristic auditable.
- Every requirement carries `evidence_quote`, the exact substring of the input
  document. Tests assert `evidence_quote in jd_text`.
- `terms` is the sorted set of canonical terms detected from a small,
  human-audited lexicon (`lexicon.py`). Requirements with no canonical term
  (for example "5+ years of experience") are marked `verifiable: false`,
  reported as `unverifiable`, and excluded from coverage denominators.

## 4. Public services and published boundaries

Online mode calls only the public GitHub REST API over HTTPS. It never fetches
or parses HTML pages.

| Purpose | Endpoint | Notes |
| --- | --- | --- |
| user search | `GET https://api.github.com/search/users?q=<terms>&per_page=N&page=1` | JSON only; public search results |
| repo listing | `GET https://api.github.com/users/{login}/repos?per_page=N&page=1&sort=pushed&direction=desc&type=owner` | public repositories only |

Request headers: `Accept: application/vnd.github+json`, an explicit
`User-Agent` (`ai-interviewer-bonus-sourcing/1.0 (public-data screening)`), and
`X-GitHub-Api-Version: 2022-11-28`. `Authorization: Bearer $GITHUB_TOKEN` is
added only when that environment variable is set; the token is never logged or
written to output.

Bounds in the code: at most 4 search queries, `per_page` capped at 100 (25 for
search, 50 for repos), at most 30 API requests per run by default
(`--max-requests`), 10 s timeout, one page per call, at most 25 candidates.
Rate-limit handling: when `X-RateLimit-Remaining` reaches 0 the client records
`X-RateLimit-Reset` and refuses further requests; `403`/`429` with a
rate-limit message, `Retry-After`, or a secondary limit raises
`RateLimitError` with the reset epoch and the run stops cleanly with
`status: "rate_limited"` (exit 3). No retry loop or unbounded backoff.

### Terms and conditions boundaries (summary, not legal advice)

Public GitHub data is used under GitHub's published terms. Re-read the
current text before relying on this summary:

- GitHub Terms of Service: <https://docs.github.com/en/site-policy/github-terms/github-terms-of-service>
- GitHub Acceptable Use Policies: <https://docs.github.com/en/site-policy/acceptable-use-policies/github-acceptable-use-policies>
- REST API rate limits: <https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api>
- Search users API: <https://docs.github.com/en/rest/search/search#search-users>
- List repositories for a user: <https://docs.github.com/en/rest/repos/repos#list-repositories-for-a-user>
- GitHub Privacy Statement: <https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement>

The implementation follows these practical boundaries:

- **Public data only.** No authentication into a candidate's account, no
  private repositories, no scraping of profile pages, no data purchases.
- **API terms, not scraping.** Only documented JSON endpoints are used; HTML is
  never parsed. Requests carry an identifying User-Agent.
- **Rate limits are respected.** The client stops at the published reset time
  rather than hammering the API, and enforces its own request budget.
- **No resale or redistribution of GitHub data.** The output is a local
  screening aid for one run; it is not a dataset product.
- **Attribution.** Output records the public `login` and `profile_url` so a
  human can attribute every claim to its public source.
- **Candidate privacy.** Only public profile fields and public repository
  metadata are touched. No contact details, no attempt to de-anonymize, and
  nothing is persisted by the tool (see section 6).
- **No automated hiring decision.** Coverage and rank keys order candidates
  for human review only; they are not eligibility, rejection or hiring
  decisions. Every result carries the `disclaimer` string.

Offline mode makes no public-service calls at all. Its fixture profiles are
synthetic and clearly non-personal.

## 5. Verification logic

`verify.py` scores each requirement against the candidate's public repos. A
requirement is `verified` only when at least one concrete locator exists.
Otherwise it is `unverified`; the code never emits a negative claim such as
"does not know X".

| Requirement term | Evidence checked | `field` in evidence |
| --- | --- | --- |
| language / framework / tool (`python`, `java`, `react`, `aws`, ...) | repo `language`, topics, declared dependencies, build manifests, README + description keyword match | `language`, `topics`, `dependencies`, `manifest`, `readme`, `description` |
| `testing` | test file or directory (`tests/`, `test_*.py`, `*_test.go`, `*.test.ts`, `*Test.java`, ...) plus dependency evidence | `tests`, `dependencies` |
| `ci` | `.github/workflows/*`, `.gitlab-ci.yml`, `Jenkinsfile`, `.travis.yml`, `azure-pipelines.yml` | `ci` |
| `docker` | `Dockerfile` / `docker-compose` manifest, topic, dependency | `manifest`, `topics`, `dependencies` |
| `portfolio` | `public_repos >= 2` on the public profile | `public_repos` |
| `activity` | a repo `pushed_at` within 365 days of `--as-of` (default `2026-12-03`) | `pushed_at` |

Every evidence object is `{repo, field, path, detail}`. `repo` is a public
repository name (or `<profile>` for profile-level counts), `field` is the API
field or derived check, and `path` is the file or dependency or topic when one
exists. This is the audit trail a reviewer can re-check against the public
profile.

Output per candidate:

- `must_total`, `must_verified`, `must_coverage` (0..1, 4 dp) — verifiable
  must-haves only;
- `nice_total`, `nice_verified`, `nice_coverage` — verifiable good-to-haves;
- `unverifiable` — requirement ids with no machine-checkable term;
- `requirements` — one result per requirement with status, matched terms and
  evidence;
- `rank_key` — ordered tuple
  `(must_verified, nice_verified, must_coverage, nice_coverage,
  repos_active_in_365_days, public_repos)`;
- `explanation` — human-readable lines, including "not a negative claim" for
  unverified items and "not a hiring score" for the rank key.

Candidates are sorted by `rank_key` descending, then `login` ascending, so the
order is deterministic.

### Limits of the verification

- Online mode reads **repo metadata only** (`language`, `topics`,
  `description`, `pushed_at`, stars) from the two endpoints above. It does not
  fetch file trees or README contents, so file/manifest/test evidence is only
  available in offline fixtures or when the API metadata itself exposes it.
  This is deliberate: it keeps requests bounded and avoids extra scraping.
- The GitHub `language` field is owner/auto declared; it proves a repo is
  labelled with a language, not that the candidate wrote every line.
- README/topic keyword matches are weak evidence and are labelled as such.
- The technology lexicon is finite. An unseen technology makes a requirement
  `unverifiable`, not failed.
- Absence of evidence is not evidence of absence: empty or sparse public
  profiles produce low coverage without any negative judgement.
- A "verified" requirement means "public evidence exists that matches this
  requirement", not "the candidate is qualified".

## 6. What the code stores

- **Nothing is persisted.** Online runs hold results in memory and print JSON
  or a text summary to stdout. There is no database, cache, telemetry, cookie
  or file write, and no analytics service.
- **No secrets are printed.** `GITHUB_TOKEN` is read from the environment and
  used only in the request `Authorization` header.
- **Only public fields are emitted.** Per candidate: `login`, display `name`,
  `profile_url`, `followers`, `public_repos`, `bio` (public profile text), and
  public repo metadata. No email, phone, address, or other contact data.
- **Offline fixtures are synthetic.** `bonus/sourcing/fixtures/pool.json`
  contains invented logins and repositories, checked into the repository.

## 7. Tests

```bash
python3 -m pytest -q bonus/sourcing/tests
```

The suite is fully offline. It covers vague-JD refusal, must-vs-nice
extraction with verbatim quotes, deterministic offline sourcing and ranking,
verification evidence locators, rate-limit and request-budget handling through
a fake transport, CLI JSON, and an isolation test asserting that no core module
(`interviewer/`, `harness/`, `ranking/`, `scripts/`, `copilot.py`) references
`bonus`, and that `bonus/sourcing` imports no core package.

`tests/conftest.py` only adds the repository root to `sys.path`.
