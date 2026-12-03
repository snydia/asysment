import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "bonus.sourcing.cli", *args],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=False,
    )


def test_cli_jd_json():
    result = run_cli("jd", "--jd", str(FIXTURES / "jd_senior_python.md"), "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["must_have"]
    assert payload["good_to_have"]


def test_cli_refused_jd_exits_zero(tmp_path):
    jd_path = tmp_path / "vague_jd.md"
    jd_path.write_text("We need a rockstar ninja team player.", encoding="utf-8")
    result = run_cli("jd", "--jd", str(jd_path), "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "refused"
    assert payload["reason"]


def test_cli_offline_source_json():
    result = run_cli(
        "source",
        "--jd",
        str(FIXTURES / "jd_senior_python.md"),
        "--offline",
        str(FIXTURES / "pool.json"),
        "--limit",
        "3",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert len(payload["candidates"]) == 3
    assert payload["candidates"][0]["login"] == "orion-python"


def test_cli_verify_json():
    result = run_cli(
        "verify",
        "--jd",
        str(FIXTURES / "jd_senior_python.md"),
        "--offline",
        str(FIXTURES / "pool.json"),
        "--login",
        "orion-python",
        "--json",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["verification"]["must_verified"] == 4
