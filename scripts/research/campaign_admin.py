"""Administrative CLI for H-MARS research campaign evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hmars.monitoring.research_campaign import ResearchCampaign


def _print_json(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    """Build the campaign administration command parser."""

    parser = argparse.ArgumentParser(
        description="Verify, summarize, or freeze an H-MARS research campaign."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("status", "verify", "rebuild-summary", "freeze"):
        child = subparsers.add_parser(command)
        child.add_argument("--campaign-root", type=Path, required=True)
    return parser


def main() -> int:
    """Execute one non-destructive campaign administration command."""

    args = build_parser().parse_args()
    campaign = ResearchCampaign(args.campaign_root)
    if args.command == "status":
        _print_json(campaign.rebuild_summary())
        return 0
    if args.command == "verify":
        summary = campaign.rebuild_summary()
        _print_json(
            {
                "ledger_valid": campaign.verify_ledger(),
                "failure_manifest_valid": campaign.verify_failure_manifest(),
                "snapshot_valid": (
                    campaign.verify_evidence_snapshot()
                    if campaign.evidence_snapshot_path.exists()
                    else None
                ),
                "status_counts": summary["status_counts"],
            }
        )
        return 0
    if args.command == "rebuild-summary":
        _print_json(campaign.rebuild_summary())
        return 0
    if args.command == "freeze":
        _print_json(campaign.freeze_evidence_snapshot())
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
