# Review guide

For Claude Code Review, `/code-review` and human reviewers of this repo.

## Important

Report a finding as Important only when it is one of these:

- A bug that changes what a user or caller gets: wrong output, a crash, lost or corrupted data.
- A security problem: a secret in code or logs, missing validation or auth at a trust boundary, injection.
- Behaviour that changed with no test covering it, or a test weakened, skipped or deleted to get green.
- A change that breaks this repo's check (`make check`) or a rule in `CLAUDE.md`.

Everything else is a nit.

## Nits

At most 3 nits per review, each prefixed `nit:`. If there are more, add one line saying "plus N similar" and stop. Do not report anything the formatter or linter already settles.

## Skip

Do not review, and do not count toward any finding:

- Lockfiles: `uv.lock`
- Generated or vendored files: `results/*.json` and `results/*.md` (backtest artifacts written by `scripts/run_*.py`; do not read them line by line, but a change to one must come with the script run that produced it and pass `uv run python scripts/audit_results.py`)

## Evidence

Every finding cites `path/to/file:line` and says what breaks and which input or state triggers it. A finding without a `file:line` is not reported.
