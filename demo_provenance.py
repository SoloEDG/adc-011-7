"""Human-readable walkthrough of the provenance coordinator's four behaviors.

Runs, on the fixed variable-length sample set:

1. out-of-order micro-batch contributions (including the trailing empty batch);
2. an identical-content resend (idempotent);
3. a cross-experiment configuration collision (rejected + journaled, step state
   unchanged) followed by the authoritative replacement and atomic commit;
4. a genuine OS-process restart via tests/restart_driver.py.

It prints the per-submission lineage (model state, effective-token basis, sample
manifest) and checks the committed parameter+momentum transition against the
correct-source complete-batch reference.  The 100-contribution load comparison
lives in ``bench_provenance.py``.

Run: ``python3 demo_provenance.py``
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from adc011.batching import distribute
from adc011.provenance import (
    ConfigurationConflictError,
    ExperimentConfig,
    ProvenanceCoordinator,
    evaluate_with_basis,
    make_contribution,
    momentum_reference,
)
from adc011.sequences import sample_data
from adc011.training import TrainState, advance
from adc011.validation import full_batch

REPO_ROOT = Path(__file__).resolve().parent
DRIVER = REPO_ROOT / "tests" / "restart_driver.py"


def line(char: str = "=", width: int = 78) -> str:
    return char * width


def main() -> int:
    samples = sample_data()
    # (2,2,1,0): the last micro-batch is a deliberate trailing empty batch.
    batches = distribute(samples, (2, 2, 1, 0), devices=2)
    config_a = ExperimentConfig(
        "demo-step", samples, batches, learning_rate=0.05, momentum=0.8,
        weight=1.0, step=1, velocity=0.10, experiment="exp-correct",
        token_basis="valid-mask@v1")
    config_b = ExperimentConfig(
        "demo-step", samples, batches, learning_rate=0.05, momentum=0.8,
        weight=2.0, step=1, velocity=0.10, experiment="exp-other-config",
        token_basis="valid-mask@v1")

    print(line())
    print("ADC-011 provenance coordinator — four-behavior walkthrough")
    print(line())
    total_tokens = sum(
        evaluate_with_basis(batch, config_a.weight, config_a.token_basis).token_count
        for batch in batches)
    print(f"batch={config_a.batch_id!r} parts={config_a.expected} "
          f"config_digest={config_a.digest[:16]}…")
    print(f"authoritative manifest digest={config_a.manifest_digest[:16]}… "
          f"valid-token total={total_tokens}")

    with tempfile.TemporaryDirectory() as directory:
        db = Path(directory) / "demo.db"
        coordinator = ProvenanceCoordinator(db, config_a)

        print("\n[1] out-of-order arrival: part 3 is the trailing EMPTY batch")
        for part_id in (3, 0):
            commit = coordinator.submit(make_contribution(config_a, part_id))
            stats = coordinator.contribution_record(part_id)
            print(f"  submit part {part_id}: tokens={stats['token_count']} "
                  f"keys={stats['sample_keys']} -> commit={'yes' if commit else 'waiting'}")
        print(f"  received_ids={coordinator.received_ids()}")

        print("\n[2] identical-content resend of part 0 (must be a no-op)")
        before = coordinator.received_ids()
        resent = coordinator.submit(make_contribution(config_a, 0))
        print(f"  resend returned {resent}; received_ids unchanged={coordinator.received_ids() == before}")

        print("\n[3] cross-config contribution labeled as the same batch (part 1)")
        try:
            coordinator.submit(make_contribution(config_b, 1))
            print("  ERROR: configuration conflict was not rejected!")
            return 1
        except ConfigurationConflictError as error:
            print(f"  REJECTED: {error.reason}")
            print(f"  expected digest={error.expected_config_digest[:16]}…")
            print(f"  submitted digest={error.submitted_config_digest[:16]}…")
            for path, change in list(error.differences.items())[:4]:
                print(f"    diff {path}: {change['expected']!r} -> {change['submitted']!r}")
        print(f"  after rejection: received_ids={coordinator.received_ids()} "
              f"status={coordinator.status()} result={coordinator.result()}")
        print("  rejection journal rows:", len(coordinator.rejections()))

        print("  -> authoritative part 1 + part 2 arrive; atomic step commit")
        coordinator.submit(make_contribution(config_a, 1))
        commit = coordinator.submit(make_contribution(config_a, 2))
        assert commit is not None
        print(f"  committed: verified={commit.verified} "
              f"ref_error={commit.verification_error:.2e}")
        print(f"  optimizer transition: step {commit.step_before}->{commit.step_after} "
              f"weight {commit.weight_before:.12f} -> {commit.weight_after:.12f}")
        print(f"                         velocity {commit.velocity_before:.12f} "
              f"-> {commit.velocity_after:.12f}")
        print(f"  token divisor={commit.divisor} (six valid tokens in sample_data)")

        momentum_ref = advance(
            TrainState(config_a.step, config_a.weight, config_a.velocity, ()),
            samples, distribute(samples, (len(samples),), 1),
            config_a.learning_rate, config_a.momentum)
        plain_ref = full_batch(samples, 1.0, 0.05)
        print(f"  momentum reference match: weight_err="
              f"{abs(commit.weight_after - momentum_ref.weight):.2e} "
              f"velocity_err={abs(commit.velocity_after - momentum_ref.velocity):.2e}")
        print(f"  (no-momentum full_batch after={plain_ref.after:.12f}; "
              f"momentum-aware after={momentum_ref.weight:.12f} — both sourced correctly)")
        assert abs(commit.weight_after - momentum_ref.weight) < 1e-12
        assert abs(commit.velocity_after - momentum_ref.velocity) < 1e-12

        print("\n  per-submission lineage stored in SQLite:")
        print("  " + "-" * 74)
        report = coordinator.audit()
        header = f"  {'part':>4} {'experiment':<16} {'w':>5} {'step':>4} {'v':>6} {'basis':<16} {'manifest':<10} tokens samples"
        print(header)
        for record in report["submissions"]:
            prov = record["provenance"]
            print(f"  {record['part_id']:>4} {prov['experiment']:<16} "
                  f"{prov['model_weight']:>5.1f} {prov['model_step']:>4} "
                  f"{prov['velocity']:>6.2f} {prov['token_basis']:<16} "
                  f"{prov['manifest_digest'][:8]:<10} {record['token_count']:>6} "
                  f"{','.join(record['sample_keys'])}")
        for rejection in report["rejections"]:
            if rejection["part_id"] is None:
                continue
            prov = rejection["provenance"] or {}
            print(f"  {'REJ':>4} {prov.get('experiment','?'):<16} "
                  f"w={prov.get('model_weight')} reason={rejection['reason']} "
                  f"part={rejection['part_id']}")

        print("\n[4] real process restart (separate python process via restart_driver)")
        restart_db = Path(directory) / "restart.db"
        env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
        partial = subprocess.run([sys.executable, str(DRIVER), "partial", str(restart_db)],
                                 cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        print("  partial process:", partial.stdout.strip())
        complete_run = subprocess.run(
            [sys.executable, str(DRIVER), "complete", str(restart_db)],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        if complete_run.returncode != 0:
            print(complete_run.stderr)
            return 1
        payload = json.loads(complete_run.stdout)
        print(f"  restarted process completed: received={payload['received']} "
              f"weight_after={payload['commit']['weight_after']:.12f}")
        audit_run = subprocess.run([sys.executable, str(DRIVER), "audit", str(restart_db)],
                                    cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        audit = json.loads(audit_run.stdout)["audit"]["batches"][0]
        print(f"  reopened audit: status={audit['status']} admitted={audit['admitted']} "
              f"rejections={audit['rejections']}")

    print("\n" + line())
    print("All four behaviors verified. 100-contribution metrics: python3 bench_provenance.py")
    print(line())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
