# bonus/sourcing

Optional, fully isolated candidate-sourcing aid for Milestone 5. It does not
import `interviewer/`, `harness/`, `ranking/`, `scripts/` or `copilot.py`, and
nothing there imports it.

See [`doc/bonus_sourcing.md`](../../doc/bonus_sourcing.md) for the pipeline,
public-data boundaries, verification logic and limits.

```bash
python3 -m bonus.sourcing.cli jd --jd path/to/jd.md --json
python3 -m bonus.sourcing.cli source --jd path/to/jd.md \
  --offline bonus/sourcing/fixtures/pool.json --limit 5 --json
python3 -m bonus.sourcing.cli verify --jd path/to/jd.md --profile candidate.json --json
python3 -m pytest -q bonus/sourcing/tests
```

Online mode uses only the public GitHub REST API (`/search/users`,
`/users/{login}/repos`) and reads `GITHUB_TOKEN` if set. Offline mode uses the
synthetic fixture at `fixtures/pool.json` and needs no network. Exit code 3
means the GitHub rate limit stopped the run early.
