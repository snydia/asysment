"""Command line entry point for the isolated bonus sourcing pipeline.

Examples::

    python3 -m bonus.sourcing.cli jd --jd job.md --json
    python3 -m bonus.sourcing.cli source --jd job.md --offline fixtures/pool.json --limit 5 --json
    python3 -m bonus.sourcing.cli verify --jd job.md --profile candidate.json --json

Exit codes: 0 normal result (including a documented JD refusal), 2 bad input,
3 the GitHub rate limit stopped the run early.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from .github_client import GitHubClient, OfflineGitHubClient
from .jd import analyze
from .models import DISCLAIMER, MUST, NICE, STATUS_RATE_LIMITED, to_dict
from .pipeline import outcome_payload, source
from .verify import DEFAULT_AS_OF, candidate_from_mapping, verify_candidate

DEFAULT_FIXTURE = str(Path(__file__).resolve().parent / "fixtures" / "pool.json")


def _read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _emit(payload: dict[str, Any], as_json: bool, render_human: Any) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        print(render_human(payload))


def jd_payload(analysis: Any) -> dict[str, Any]:
    return {
        "status": analysis.status,
        "source": "jd",
        "disclaimer": DISCLAIMER,
        "reason": analysis.reason,
        "signals": list(analysis.signals),
        "role_scope": analysis.role_scope,
        "must_have": [to_dict(r) for r in analysis.requirements_of(MUST)],
        "good_to_have": [to_dict(r) for r in analysis.requirements_of(NICE)],
        "requirements": [to_dict(r) for r in analysis.requirements],
    }


def _render_jd(payload: dict[str, Any]) -> str:
    lines = [f"status: {payload['status']}"]
    if payload["status"] != "ok":
        lines.append(f"reason: {payload['reason']}")
        return "\n".join(lines)
    lines.append(f"role scope: {payload['role_scope']}")
    must = payload["must_have"]
    nice = payload["good_to_have"]
    lines.append(f"requirements: {len(must)} must-have, {len(nice)} good-to-have")
    for item in must:
        lines.append(f"  [must] {item['text']}")
    for item in nice:
        lines.append(f"  [nice] {item['text']}")
    return "\n".join(lines)


def _render_source(payload: dict[str, Any]) -> str:
    lines = [f"status: {payload['status']}"]
    if payload["status"] == "refused":
        lines.append(f"reason: {payload['job_description']['reason']}")
        return "\n".join(lines)
    lines.append(f"queries: {', '.join(payload['queries']) or '(none)'}")
    for candidate in payload["candidates"]:
        lines.append(
            f"  {candidate['login']}: must {candidate['must_verified']}/{candidate['must_total']}"
            f", nice {candidate['nice_verified']}/{candidate['nice_total']}"
            f", rank_key {candidate['rank_key']}"
        )
    for note in payload["notes"]:
        lines.append(f"note: {note}")
    return "\n".join(lines)


def _render_verify(payload: dict[str, Any]) -> str:
    verification = payload["verification"]
    lines = [
        f"candidate: {verification['login']}",
        f"must-have coverage: {verification['must_verified']}/{verification['must_total']}",
        f"good-to-have coverage: {verification['nice_verified']}/{verification['nice_total']}",
        f"rank_key: {verification['rank_key']}",
    ]
    lines.extend(f"  {line}" for line in verification["explanation"])
    return "\n".join(lines)


def _offline_client(path: str | None) -> OfflineGitHubClient:
    return OfflineGitHubClient(path or DEFAULT_FIXTURE)


def cmd_jd(args: argparse.Namespace) -> int:
    analysis = analyze(_read_text(args.jd))
    _emit(jd_payload(analysis), args.json, _render_jd)
    return 0


def cmd_source(args: argparse.Namespace) -> int:
    analysis = analyze(_read_text(args.jd))
    client = _offline_client(args.offline) if args.offline is not None else GitHubClient(
        token=os.environ.get("GITHUB_TOKEN") or None,
        timeout=args.timeout,
        max_requests=args.max_requests,
    )
    outcome = source(
        analysis,
        client,
        limit=args.limit,
        as_of=args.as_of,
        max_candidates=args.max_candidates,
    )
    payload = outcome_payload(outcome)
    payload["disclaimer"] = DISCLAIMER
    _emit(payload, args.json, _render_source)
    return 3 if outcome.status == STATUS_RATE_LIMITED else 0


def _load_profile(args: argparse.Namespace) -> dict[str, Any]:
    if args.profile:
        return json.loads(_read_text(args.profile))
    if args.offline is None or not args.login:
        raise SystemExit("verify needs --profile PATH, or --offline POOL --login LOGIN")
    pool = json.loads(_read_text(args.offline))
    for user in pool.get("users", []):
        if user.get("login") == args.login:
            return user
    raise SystemExit(f"login {args.login!r} not found in {args.offline}")


def cmd_verify(args: argparse.Namespace) -> int:
    analysis = analyze(_read_text(args.jd))
    if analysis.status != "ok":
        payload = {
            "status": "refused",
            "disclaimer": DISCLAIMER,
            "job_description": to_dict(analysis),
        }
        _emit(payload, args.json, lambda _: f"status: refused\nreason: {analysis.reason}")
        return 0
    profile = _load_profile(args)
    candidate = candidate_from_mapping(profile)
    verification = verify_candidate(candidate, analysis, as_of=args.as_of)
    payload = {
        "status": "ok",
        "disclaimer": DISCLAIMER,
        "job_description": to_dict(analysis),
        "verification": to_dict(verification),
    }
    _emit(payload, args.json, _render_verify)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m bonus.sourcing.cli",
        description="Isolated public-data candidate sourcing aid (bonus feature).",
    )
    parser.add_argument("--version", action="version", version="bonus-sourcing 1.0")
    subparsers = parser.add_subparsers(dest="command", required=True)

    jd_parser = subparsers.add_parser("jd", help="extract requirements or refuse a vague JD")
    jd_parser.add_argument("--jd", required=True, help="path to a job description file")
    jd_parser.add_argument("--json", action="store_true", help="emit JSON")
    jd_parser.set_defaults(func=cmd_jd)

    source_parser = subparsers.add_parser(
        "source", help="search, verify and rank candidates"
    )
    source_parser.add_argument("--jd", required=True, help="path to a job description file")
    source_parser.add_argument(
        "--offline",
        nargs="?",
        const=DEFAULT_FIXTURE,
        default=None,
        metavar="POOL_JSON",
        help="use a deterministic local fixture instead of the GitHub API",
    )
    source_parser.add_argument("--limit", type=int, default=5)
    source_parser.add_argument("--max-candidates", type=int, default=25)
    source_parser.add_argument("--max-requests", type=int, default=30)
    source_parser.add_argument("--timeout", type=float, default=10.0)
    source_parser.add_argument("--as-of", default=DEFAULT_AS_OF)
    source_parser.add_argument("--json", action="store_true", help="emit JSON")
    source_parser.set_defaults(func=cmd_source)

    verify_parser = subparsers.add_parser(
        "verify", help="verify one public profile against a JD"
    )
    verify_parser.add_argument("--jd", required=True)
    verify_parser.add_argument("--profile", help="path to one candidate JSON object")
    verify_parser.add_argument("--offline", help="fixture pool containing --login")
    verify_parser.add_argument("--login", help="login to read from --offline pool")
    verify_parser.add_argument("--as-of", default=DEFAULT_AS_OF)
    verify_parser.add_argument("--json", action="store_true", help="emit JSON")
    verify_parser.set_defaults(func=cmd_verify)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except FileNotFoundError as error:
        print(f"error: file not found: {error.filename}", file=sys.stderr)
        return 2
    except (ValueError, SystemExit) as error:
        if isinstance(error, SystemExit) and error.code in (0, None):
            raise
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
