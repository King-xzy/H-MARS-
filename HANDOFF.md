# Computer migration handoff

Date: 2026-08-30

## Repository state

- Branch: `codex/research-experiment-completion`
- Remote: `https://github.com/King-xzy/H-MARS-.git`
- Purpose of this checkpoint: preserve the physical charging execution and research-runner work before moving to another computer.
- Local `.env` is intentionally ignored and is not part of the checkpoint.

## Work included

- Physical charger rate and duration handling.
- Execution energy ledger integration.
- Charging validation and orchestration updates.
- Research campaign analysis and runner updates.
- Charging-service and research-runner regression tests.
- Research protocol and v8d diagnosis documentation.

## Verification

Run from the repository root with the pinned research environment:

```powershell
& '.\.venv-research\Scripts\python.exe' -m pytest 'tests/test_charging_service.py' 'tests/test_research_runner.py' -q
```

Migration verification on 2026-08-30: 140 tests passed.

## Restore on the new computer

```powershell
git clone https://github.com/King-xzy/H-MARS-.git
cd H-MARS-
git switch codex/research-experiment-completion
```

Recreate the project and research virtual environments from the checked-in requirements and lock files. Restore `.env` separately from a secure source; do not commit it.
