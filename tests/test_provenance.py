import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adc011.batching import distribute
from adc011.loss import evaluate
from adc011.sequences import Sequence, sample_data
from adc011.submission import Contribution
from adc011.training import TrainState, advance
from adc011.validation import full_batch
from adc011.provenance import (
    TOKEN_BASIS_ALL_POSITIONS,
    TOKEN_BASIS_VALID_MASK,
    ConfigurationConflictError,
    ExperimentConfig,
    ProvenanceCoordinator,
    ProvenancedContribution,
    Provenance,
    database_audit,
    make_contribution,
    momentum_reference,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVER = Path(__file__).with_name("restart_driver.py")


def make_config(samples=None, sizes=(1, 0, 2, 2), devices=2, **overrides):
    samples = samples if samples is not None else sample_data()
    batches = distribute(samples, sizes, devices)
    params = dict(batch_id="prov-step", samples=samples, batches=batches,
                  learning_rate=0.05, momentum=0.0, weight=1.0)
    params.update(overrides)
    return ExperimentConfig(**params)


def complete(coordinator, config, order=None):
    order = order if order is not None else config.expected
    commit = None
    for part_id in order:
        commit = coordinator.submit(make_contribution(config, part_id))
    assert commit is not None
    return commit


class ProvenanceHappyPathTests(unittest.TestCase):
    def test_out_of_order_commit_matches_correct_full_batch_reference(self):
        config = make_config(momentum=0.8, velocity=0.3)
        reference = advance(
            TrainState(config.step, config.weight, config.velocity, ()),
            config.samples,
            distribute(config.samples, (len(config.samples),), 1),
            config.learning_rate, config.momentum)
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config)
            commit = complete(coordinator, config, order=(3, 1, 0, 2))
            self.assertTrue(commit.verified)
            self.assertLess(commit.verification_error, 1e-12)
            self.assertAlmostEqual(commit.weight_after, reference.weight, places=12)
            self.assertAlmostEqual(commit.velocity_after, reference.velocity, places=12)
            self.assertEqual(commit.step_after, config.step + 1)
            self.assertEqual(commit.divisor, 6)  # six valid tokens in sample_data

    def test_zero_momentum_matches_legacy_full_batch(self):
        config = make_config()  # momentum 0, velocity 0, weight 1
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config)
            commit = complete(coordinator, config, order=tuple(reversed(config.expected)))
            self.assertAlmostEqual(commit.after,
                                   full_batch(config.samples, 1.0, 0.05).after,
                                   places=12)
            self.assertEqual(commit.weight_after, commit.update.after)

    def test_trailing_empty_microbatch_is_counted_with_zero_tokens(self):
        # Sizes partition all five samples; the final micro-batch is empty.
        config = make_config(sizes=(2, 2, 1, 0), devices=2,
                             batch_id="trailing-empty")
        self.assertEqual(config.batches[-1].samples, ())
        self.assertEqual(evaluate(config.batches[-1], 1.0).token_count, 0)
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config)
            commit = complete(coordinator, config, order=(0, 1, 3, 2))
            self.assertEqual(commit.divisor, 6)
            reference = full_batch(config.samples, 1.0, config.learning_rate)
            self.assertAlmostEqual(commit.after, reference.after, places=12)
            self.assertEqual(coordinator.received_ids(), (0, 1, 2, 3))

    def test_leading_and_middle_empty_batches_align(self):
        config = make_config(sizes=(0, 0, 3, 2), devices=3, batch_id="empty-mix")
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config)
            commit = complete(coordinator, config)
            self.assertEqual(commit.divisor, 6)
            self.assertAlmostEqual(
                commit.after, full_batch(config.samples, 1.0, 0.05).after, places=12)


class ResubmissionAndRestartTests(unittest.TestCase):
    def test_identical_resend_is_idempotent_in_process(self):
        config = make_config()
        contribution = make_contribution(config, 0)
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config)
            self.assertIsNone(coordinator.submit(contribution))
            self.assertIsNone(coordinator.submit(contribution))
            self.assertEqual(coordinator.received_ids(), (0,))
            commit = complete(coordinator, config, order=(1, 2, 3))
            again = coordinator.submit(contribution)
            self.assertEqual(again, commit)
            self.assertEqual(coordinator.received_ids(), (0, 1, 2, 3))

    def test_reopen_preserves_admission_and_single_commit(self):
        config = make_config(momentum=0.8, velocity=0.2)
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "p.db"
            first = ProvenanceCoordinator(db, config)
            first.submit(make_contribution(config, 0))
            first.submit(make_contribution(config, 2))
            reopened = ProvenanceCoordinator(db, config)
            self.assertEqual(reopened.received_ids(), (0, 2))
            # Same-content resend of an admitted part is a no-op.
            self.assertIsNone(reopened.submit(make_contribution(config, 2)))
            # A new part still leaves the step incomplete.
            self.assertIsNone(reopened.submit(make_contribution(config, 1)))
            self.assertEqual(reopened.received_ids(), (0, 1, 2))
            # The last missing part atomically commits exactly once.
            final = reopened.submit(make_contribution(config, 3))
            self.assertIsNotNone(final)
            self.assertTrue(final.verified)
            restarted = ProvenanceCoordinator(db, config)
            self.assertEqual(restarted.result(), final)
            self.assertEqual(restarted.submit(make_contribution(config, 1)), final)
            audit = database_audit(db)["batches"][0]
            self.assertEqual((audit["status"], audit["admitted"], audit["rejections"]),
                             ("committed", 4, 0))

    def test_real_process_restart_driver(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "restart.db"
            env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
            partial = subprocess.run(
                [sys.executable, str(DRIVER), "partial", str(db)],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(partial.returncode, 0, partial.stderr)
            self.assertEqual(json.loads(partial.stdout)["received"], [0])
            complete_run = subprocess.run(
                [sys.executable, str(DRIVER), "complete", str(db)],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(complete_run.returncode, 0, complete_run.stderr)
            payload = json.loads(complete_run.stdout)
            self.assertEqual(payload["received"], [0, 1])
            commit = payload["commit"]
            config = ExperimentConfig(
                "restart-step", sample_data(),
                distribute(sample_data(), (2, 3), 2),
                learning_rate=0.05, momentum=0.8, weight=1.0,
                step=3, velocity=0.25, experiment="restart-exp")
            reference = momentum_reference(config)
            self.assertAlmostEqual(commit["weight_after"],
                                   reference["weight_after"], places=12)
            self.assertAlmostEqual(commit["velocity_after"],
                                   reference["velocity_after"], places=12)
            self.assertEqual(commit["reference_divisor"], reference["divisor"])
            audit_run = subprocess.run(
                [sys.executable, str(DRIVER), "audit", str(db)],
                cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(audit_run.returncode, 0, audit_run.stderr)
            audit = json.loads(audit_run.stdout)["audit"]["batches"][0]
            self.assertEqual(audit["status"], "committed")
            self.assertEqual(audit["admitted"], 2)


    def test_parallel_submits_commit_once_and_match_reference(self):
        config = make_config()
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "p.db"
            coordinator = ProvenanceCoordinator(db, config)
            contributions = [make_contribution(config, part_id)
                             for part_id in config.expected]
            with ThreadPoolExecutor(max_workers=4) as pool:
                outcomes = list(pool.map(coordinator.submit, contributions))
            commit = coordinator.result()
            self.assertIsNotNone(commit)
            self.assertEqual(sum(outcome is not None for outcome in outcomes), 1)
            self.assertEqual(coordinator.received_ids(), config.expected)
            self.assertAlmostEqual(
                commit.after, full_batch(config.samples, 1.0, 0.05).after, places=12)
            self.assertEqual(database_audit(db)["batches"][0]["status"], "committed")


class ConfigurationConflictTests(unittest.TestCase):
    def _two_configs(self, **b_overrides):
        samples = sample_data()
        batches = distribute(samples, (1, 0, 2, 2), 2)
        config_a = ExperimentConfig("conflict-step", samples, batches,
                                    learning_rate=0.05, momentum=0.8,
                                    weight=1.0, velocity=0.4, experiment="exp-A")
        overrides = dict(batch_id="conflict-step", samples=samples, batches=batches,
                         learning_rate=0.05, momentum=0.8, weight=2.0,
                         velocity=0.4, experiment="exp-B")
        overrides.update(b_overrides)
        config_b = ExperimentConfig(**overrides)
        return config_a, config_b

    def test_cross_config_contribution_is_rejected_and_step_never_moves(self):
        config_a, config_b = self._two_configs()
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "p.db"
            coordinator = ProvenanceCoordinator(db, config_a)
            # Half the correct step is admitted out of order.
            coordinator.submit(make_contribution(config_a, 2))
            coordinator.submit(make_contribution(config_a, 0))
            # The other experiment's contribution masquerades as missing part 1.
            bad = make_contribution(config_b, 1)
            with self.assertRaises(ConfigurationConflictError) as raised:
                coordinator.submit(bad)
            error = raised.exception
            self.assertEqual(error.reason, "config_conflict")
            self.assertEqual(error.expected_config_digest, config_a.digest)
            self.assertEqual(error.submitted_config_digest, config_b.digest)
            self.assertIn("$.state_before.weight", error.differences)
            # Bad data never entered the step; no commit and state unchanged.
            self.assertEqual(coordinator.received_ids(), (0, 2))
            self.assertIsNone(coordinator.result())
            self.assertEqual(coordinator.status(), "open")
            rejections = coordinator.rejections()
            self.assertEqual(len(rejections), 1)
            self.assertEqual(rejections[0]["part_id"], 1)
            self.assertEqual(rejections[0]["provenance"]["model_weight"], 2.0)
            # Process reopen still sees an open attempt with only the good parts.
            recovered = ProvenanceCoordinator(db, config_a)
            self.assertEqual(recovered.received_ids(), (0, 2))
            self.assertIsNone(recovered.result())
            self.assertEqual(len(recovered.rejections()), 1)
            # The authoritative contribution for part 1 is accepted and the
            # remaining part completes the step from the correct source only.
            commit = recovered.submit(make_contribution(config_a, 1))
            self.assertIsNone(commit)
            commit = recovered.submit(make_contribution(config_a, 3))
            self.assertIsNotNone(commit)
            reference = momentum_reference(config_a)
            self.assertAlmostEqual(commit.weight_after,
                                   reference["weight_after"], places=12)
            self.assertAlmostEqual(commit.velocity_after,
                                   reference["velocity_after"], places=12)
            self.assertEqual(commit.weight_before, config_a.weight)
            self.assertEqual(commit.velocity_before, config_a.velocity)
            audit = database_audit(db)["batches"][0]
            self.assertEqual((audit["status"], audit["admitted"], audit["rejections"]),
                             ("committed", 4, 1))

    def test_token_basis_conflict_is_distinguishable(self):
        config_a, config_b = self._two_configs(
            weight=1.0, token_basis=TOKEN_BASIS_ALL_POSITIONS, experiment="exp-B-tokens")
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config_a)
            with self.assertRaises(ConfigurationConflictError) as raised:
                coordinator.submit(make_contribution(config_b, 0))
            self.assertEqual(raised.exception.differences["$.token_basis"]["submitted"],
                             TOKEN_BASIS_ALL_POSITIONS)
            self.assertEqual(coordinator.received_ids(), ())

    def test_sample_manifest_conflict_is_rejected(self):
        changed = tuple(
            Sequence(sample.key, sample.values, sample.targets,
                     tuple(not flag if index == 0 else flag
                           for index, flag in enumerate(sample.valid)))
            if sample.key == "a" else sample for sample in sample_data())
        config_a = make_config(batch_id="manifest-step", experiment="exp-A")
        config_b = ExperimentConfig(
            "manifest-step", changed, distribute(changed, (1, 0, 2, 2), 2),
            learning_rate=0.05, momentum=0.0, weight=1.0, experiment="exp-B-manifest")
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config_a)
            with self.assertRaises(ConfigurationConflictError) as raised:
                coordinator.submit(make_contribution(config_b, 0))
            self.assertIn("$.manifest_digest", raised.exception.differences)
            self.assertEqual(coordinator.received_ids(), ())

    def test_reopen_with_other_config_raises_and_recovery_uses_new_attempt(self):
        config_a, config_b = self._two_configs()
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "p.db"
            attempt_zero = ProvenanceCoordinator(db, config_a, attempt=0)
            attempt_zero.submit(make_contribution(config_a, 0))
            with self.assertRaises(ConfigurationConflictError):
                ProvenanceCoordinator(db, config_b, attempt=0)
            # Recovery: a fresh attempt under the same batch id, config A.
            next_attempt = ProvenanceCoordinator.next_attempt(db, "conflict-step")
            self.assertEqual(next_attempt, 1)
            recovered = ProvenanceCoordinator(db, config_a, attempt=next_attempt)
            self.assertEqual(recovered.received_ids(), ())
            complete(recovered, config_a)
            audit = {b["attempt"]: b for b in database_audit(db)["batches"]}
            self.assertEqual(audit[0]["status"], "open")
            self.assertIsNone(audit[0]["commit"])
            self.assertEqual(audit[1]["status"], "committed")
            self.assertEqual(audit[1]["admitted"], 4)

    def test_changed_content_for_same_part_is_conflict_even_with_matching_claim(self):
        config = make_config()
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config)
            coordinator.submit(make_contribution(config, 0))
            # Same provenance claim (same config digest) but stats recomputed at
            # a different model state: content check must still reject.
            tampered_stats = evaluate(config.batches[0], 2.0)
            tampered = ProvenancedContribution(
                config.batch_id, 0, tampered_stats,
                Provenance(config.experiment, config.digest, config.model_kind,
                           config.step, config.weight, config.velocity,
                           config.token_basis, config.manifest_digest))
            with self.assertRaises(ConfigurationConflictError) as raised:
                coordinator.submit(tampered)
            self.assertEqual(raised.exception.reason, "duplicate_content_conflict")
            self.assertEqual(coordinator.received_ids(), (0,))

    def test_tampered_stats_with_valid_provenance_are_recomputed_and_rejected(self):
        config = make_config()
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config)
            honest = make_contribution(config, 0)
            fake_stats = evaluate(config.batches[0], 9.0)
            forged = ProvenancedContribution(
                config.batch_id, 0, fake_stats, honest.provenance)
            with self.assertRaises(ConfigurationConflictError) as raised:
                coordinator.submit(forged)
            self.assertEqual(raised.exception.reason, "stats_source_mismatch")
            self.assertEqual(coordinator.received_ids(), ())

    def test_abort_freezes_attempt_without_commit(self):
        config = make_config()
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config)
            coordinator.submit(make_contribution(config, 0))
            coordinator.abort("config conflict quarantine")
            self.assertEqual(coordinator.status(), "aborted")
            with self.assertRaises(Exception):
                coordinator.submit(make_contribution(config, 1))
            self.assertIsNone(coordinator.result())
            self.assertTrue(any(r["reason"].startswith("attempt_aborted")
                                for r in coordinator.rejections()))


class AuditTrailTests(unittest.TestCase):
    def test_every_submission_records_state_basis_and_manifest(self):
        config = make_config(sizes=(2, 3), devices=2, momentum=0.8,
                             velocity=0.15, step=2)
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "p.db"
            coordinator = ProvenanceCoordinator(db, config)
            bad_config = ExperimentConfig(
                config.batch_id, config.samples, config.batches,
                learning_rate=config.learning_rate, momentum=config.momentum,
                weight=7.0, velocity=config.velocity, step=config.step,
                token_basis=config.token_basis, experiment="exp-other")
            with self.assertRaises(ConfigurationConflictError):
                coordinator.submit(make_contribution(bad_config, 1))
            complete(coordinator, config, order=(1, 0))
            report = coordinator.audit()
            self.assertEqual(report["config_digest"], config.digest)
            self.assertEqual(len(report["submissions"]), 2)
            for record in report["submissions"]:
                provenance = record["provenance"]
                self.assertEqual(provenance["config_digest"], config.digest)
                self.assertEqual(provenance["model_weight"], 1.0)
                self.assertEqual(provenance["model_step"], 2)
                self.assertEqual(provenance["velocity"], 0.15)
                self.assertEqual(provenance["token_basis"], TOKEN_BASIS_VALID_MASK)
                self.assertEqual(provenance["manifest_digest"], config.manifest_digest)
                self.assertTrue(record["sample_keys"])
                self.assertGreater(record["token_count"], 0)
            rejected = report["rejections"][0]
            self.assertEqual(rejected["part_id"], 1)
            self.assertEqual(rejected["provenance"]["model_weight"], 7.0)
            # The stored config is self-contained: samples and payload digests.
            stored = ExperimentConfig.from_json(json.dumps(report["config"]))
            self.assertEqual(stored.digest, config.digest)
            self.assertEqual(tuple(s.key for s in stored.samples),
                             tuple(s.key for s in config.samples))

    def test_legacy_contribution_is_rejected_with_guidance(self):
        config = make_config()
        with tempfile.TemporaryDirectory() as directory:
            coordinator = ProvenanceCoordinator(Path(directory) / "p.db", config)
            legacy = Contribution(config.batch_id, 0,
                                  evaluate(config.batches[0], 1.0))
            with self.assertRaises(TypeError):
                coordinator.submit(legacy)


if __name__ == "__main__":
    unittest.main()
