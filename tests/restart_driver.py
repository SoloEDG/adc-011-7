"""Subprocess driver for the provenance restart test.

Phases:
  partial  <db>   admit micro-batch part 0 and exit (process dies)
  complete <db>   reopen, idempotently resend part 0, admit part 1, commit
  audit    <db>   print database_audit as JSON

It is intentionally not named ``test_*.py`` so unittest discovery ignores it.
"""
import json
import sys
from pathlib import Path

from adc011.batching import distribute
from adc011.provenance import (ExperimentConfig, ProvenanceCoordinator,
                               commit_to_json, database_audit, make_contribution)
from adc011.sequences import sample_data


def build_config() -> ExperimentConfig:
    samples = sample_data()
    batches = distribute(samples, (2, 3), devices=2)
    return ExperimentConfig("restart-step", samples, batches,
                            learning_rate=0.05, momentum=0.8,
                            weight=1.0, step=3, velocity=0.25,
                            experiment="restart-exp")


def main() -> int:
    phase, db_path = sys.argv[1], sys.argv[2]
    config = build_config()
    coordinator = ProvenanceCoordinator(Path(db_path), config)
    if phase == "partial":
        coordinator.submit(make_contribution(config, 0))
        print(json.dumps({"phase": phase, "received": coordinator.received_ids()}))
    elif phase == "complete":
        # Same-content resend after a real process restart: must be idempotent.
        duplicate = coordinator.submit(make_contribution(config, 0))
        assert duplicate is None
        commit = coordinator.submit(make_contribution(config, 1))
        assert commit is not None
        print(json.dumps({"phase": phase, "received": coordinator.received_ids(),
                          "commit": json.loads(commit_to_json(commit))}))
    elif phase == "audit":
        print(json.dumps({"phase": phase, "audit": database_audit(db_path)}))
    else:
        print(f"unknown phase {phase!r}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
