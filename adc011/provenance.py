"""Configuration-bound provenance for durable contribution coordination.

The baseline :class:`adc011.durable.DurableCoordinator` checks micro-batch
identities and rejects changed content for the same ``part_id``.  It does not
record *which experiment configuration* produced a contribution: the model
state the stats were evaluated at, the effective-token counting convention,
or the sample manifest.  Two experiments that reuse one ``batch_id`` can
therefore contaminate the same step and the assembled numbers cannot be traced.

This module adds an auditable provenance layer on top of the same SQLite
atomic-commit discipline:

* :class:`ExperimentConfig` is the single authoritative configuration of a
  step: ordered sample manifest (with per-sample payload digests), the
  micro-batch partition (``part_id`` == micro-batch index), the model state
  at step start (parameter + momentum velocity + step), optimizer settings and
  the effective-token basis.  It has a stable SHA-256 ``digest``.
* Every :class:`ProvenancedContribution` carries a :class:`Provenance` claim
  binding it to a configuration digest plus the model state / token basis /
  manifest digest its stats were produced from.
* :class:`ProvenanceCoordinator` persists every admitted contribution with
  its provenance, independently recomputes each part's stats from the
  authoritative source, and only commits the step (parameters *and*
  momentum) when the full assembly matches the correct-source complete-batch
  momentum reference.  A configuration conflict is rejected and journaled in a
  separate transaction; the failed admission rolls back and no optimizer
  state moves.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .accumulation import Update, apply_cycle
from .batching import Microbatch
from .loss import LocalStats
from .sequences import Sequence
from .submission import Contribution

SCHEMA_VERSION = "adc011.experiment-config/v1"
MODEL_KIND_SCALAR = "scalar-linear@v1"

#: The laboratory engine's original口径: a token slot counts iff its mask is
#: True; padded slots (``valid=False``) are excluded from loss, gradient and
#: the denominator.  This is the canonical "correct source" basis.
TOKEN_BASIS_VALID_MASK = "valid-mask@v1"
#: A deliberately different口径: every aligned token slot counts, including
#: masked/padded positions.  Used to demonstrate cross-config rejection.
TOKEN_BASIS_ALL_POSITIONS = "all-positions@v1"

TOKEN_BASES: dict[str, dict[str, str]] = {
    TOKEN_BASIS_VALID_MASK: {
        "policy": "valid_mask",
        "counts_masked_positions": "false",
        "description": "count only positions with Sequence.valid[i] true; padding excluded",
    },
    TOKEN_BASIS_ALL_POSITIONS: {
        "policy": "all_aligned_positions",
        "counts_masked_positions": "true",
        "description": "count every aligned values/targets/valid slot, masks ignored",
    },
}

STATS_TOL = 1e-12


class ProvenanceError(ValueError):
    """Base class for provenance/configuration failures (a ValueError)."""


class ConfigurationConflictError(ProvenanceError):
    """A contribution or reopened coordinator belongs to another config.

    Attributes carry the two configuration digests and a leaf-level diff so
    the source of the mismatch (model state, token basis, manifest, ...) is
    immediately auditable.
    """

    def __init__(self, message: str, *, batch_id: str, part_id: int | None = None,
                 expected_digest: str | None = None,
                 submitted_digest: str | None = None,
                 differences: dict[str, Any] | None = None,
                 reason: str = "configuration_conflict"):
        super().__init__(message)
        self.batch_id = batch_id
        self.part_id = part_id
        self.expected_config_digest = expected_digest
        self.submitted_config_digest = submitted_digest
        self.differences = differences or {}
        self.reason = reason


class BatchStateError(ProvenanceError):
    """The batch/attempt is committed or aborted and cannot admit more."""


class ReferenceVerificationError(ProvenanceError):
    """Assembled step does not match the correct-source full-batch reference."""


def canonical_json(value: Any) -> str:
    """Deterministic JSON text used for digests and stored configs."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha256_hex(body: str | bytes) -> str:
    if isinstance(body, str):
        body = body.encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def token_slot_included(valid: bool, token_basis: str) -> bool:
    if token_basis == TOKEN_BASIS_VALID_MASK:
        return bool(valid)
    if token_basis == TOKEN_BASIS_ALL_POSITIONS:
        return True
    raise ValueError(f"unknown effective-token basis {token_basis!r}; "
                     f"known: {sorted(TOKEN_BASES)}")


def evaluate_with_basis(batch: Microbatch, weight: float,
                        token_basis: str = TOKEN_BASIS_VALID_MASK) -> LocalStats:
    """Evaluate a micro-batch under an explicit effective-token basis.

    For :data:`TOKEN_BASIS_VALID_MASK` this is bit-for-bit the same
    computation as :func:`adc011.loss.evaluate`.
    """
    loss_sum = 0.0
    gradient_sum = 0.0
    count = 0
    for sample in batch.samples:
        for value, target, valid in zip(sample.values, sample.targets, sample.valid):
            if token_slot_included(valid, token_basis):
                error = weight * value - target
                loss_sum += error * error
                gradient_sum += 2.0 * error * value
                count += 1
    return LocalStats(batch.device, tuple(sample.key for sample in batch.samples),
                      count, loss_sum, gradient_sum)


def stats_equal(actual: LocalStats, expected: LocalStats,
                 tol: float = STATS_TOL) -> bool:
    """Compare identity fields exactly and floats with a tight tolerance."""
    return (actual.device == expected.device
            and actual.sample_keys == expected.sample_keys
            and actual.token_count == expected.token_count
            and math_isclose(actual.loss_sum, expected.loss_sum, tol)
            and math_isclose(actual.gradient_sum, expected.gradient_sum, tol))


def math_isclose(a: float, b: float, tol: float) -> bool:
    if a == b:
        return True
    scale = max(1.0, abs(a), abs(b))
    return abs(a - b) <= tol * scale


@dataclass(frozen=True)
class ManifestEntry:
    key: str
    payload_digest: str
    values: tuple[float, ...]
    targets: tuple[float, ...]
    valid: tuple[bool, ...]


def sample_payload_digest(sample: Sequence) -> str:
    return sha256_hex(canonical_json({
        "values": list(sample.values),
        "targets": list(sample.targets),
        "valid": list(sample.valid),
    }))


def build_manifest(samples: tuple[Sequence, ...]) -> tuple[ManifestEntry, ...]:
    return tuple(ManifestEntry(sample.key, sample_payload_digest(sample),
                               sample.values, sample.targets, sample.valid)
                 for sample in samples)


def manifest_digest(entries: tuple[ManifestEntry, ...]) -> str:
    return sha256_hex(canonical_json([
        {"key": entry.key, "payload_digest": entry.payload_digest}
        for entry in entries
    ]))


def diff_canonical(expected: Any, submitted: Any, path: str = "$") -> dict[str, Any]:
    """Leaf-level diff of two canonical-JSON structures.

    Returns ``{dotted_path: {"expected": x, "submitted": y}}``.  Digest and
    scalar identity axes are compared directly; nested lists are indexed.
    """
    differences: dict[str, Any] = {}
    if type(expected) is not type(submitted):
        differences[path] = {"expected": expected, "submitted": submitted}
        return differences
    if isinstance(expected, dict):
        for key in sorted(set(expected) | set(submitted)):
            child = f"{path}.{key}"
            if key not in expected:
                differences[child] = {"expected": None, "submitted": submitted[key]}
            elif key not in submitted:
                differences[child] = {"expected": expected[key], "submitted": None}
            else:
                differences.update(diff_canonical(expected[key], submitted[key], child))
    elif isinstance(expected, list):
        if len(expected) != len(submitted):
            differences[path + ".length"] = {"expected": len(expected),
                                              "submitted": len(submitted)}
        for index, (left, right) in enumerate(zip(expected, submitted)):
            differences.update(diff_canonical(left, right, f"{path}[{index}]"))
    elif expected != submitted:
        differences[path] = {"expected": expected, "submitted": submitted}
    return differences


@dataclass(frozen=True)
class ExperimentConfig:
    """The immutable experiment configuration bound to one logical step.

    ``batches[i]`` is the micro-batch with ``part_id == i``; concatenating
    their samples must reproduce ``samples`` in order.  ``weight`` and
    ``velocity`` are the optimizer state *before* the step; the commit record
    carries both before/after states so a conflict leaves the stored state
    untouched.
    """

    batch_id: str
    samples: tuple[Sequence, ...]
    batches: tuple[Microbatch, ...]
    learning_rate: float = 0.05
    momentum: float = 0.0
    weight: float = 1.0
    step: int = 0
    velocity: float = 0.0
    token_basis: str = TOKEN_BASIS_VALID_MASK
    experiment: str = "experiment"
    model_kind: str = MODEL_KIND_SCALAR
    expected: tuple[int, ...] = ()
    manifest: tuple[ManifestEntry, ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.batch_id, str) or not self.batch_id:
            raise ValueError("batch_id must be a nonempty string")
        if not self.samples:
            raise ValueError("experiment config requires the authoritative sample list")
        if not self.batches:
            raise ValueError("experiment config requires at least one micro-batch")
        if self.token_basis not in TOKEN_BASES:
            raise ValueError(f"unknown token basis {self.token_basis!r}")
        if self.learning_rate < 0 or not (0.0 <= self.momentum < 1.0):
            raise ValueError("invalid optimizer settings")
        if self.step < 0:
            raise ValueError("step must be nonnegative")
        for name in ("weight", "velocity", "learning_rate", "momentum"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or value != value or value in (
                    float("inf"), float("-inf")):
                raise ValueError(f"{name} must be finite")
        expected = self.expected or tuple(range(len(self.batches)))
        if len(expected) != len(self.batches) or len(set(expected)) != len(expected):
            raise ValueError("expected part ids must be unique and match micro-batches")
        if expected != tuple(range(len(self.batches))):
            raise ValueError("provenance layer numbers part_id by micro-batch index")
        flattened = tuple(sample.key for batch in self.batches for sample in batch.samples)
        keys = tuple(sample.key for sample in self.samples)
        if flattened != keys or len(set(keys)) != len(keys):
            raise ValueError("micro-batches must preserve the unique sample manifest order")
        for batch in self.batches:
            if batch.device < 0:
                raise ValueError("device ids must be nonnegative")
        if not self.manifest:
            object.__setattr__(self, "manifest", build_manifest(self.samples))
        elif tuple(entry.key for entry in self.manifest) != keys:
            raise ValueError("manifest entries must match the sample list")
        object.__setattr__(self, "expected", expected)

    @property
    def manifest_digest(self) -> str:
        return manifest_digest(self.manifest)

    def canonical_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "batch_id": self.batch_id,
            "experiment": self.experiment,
            "model_kind": self.model_kind,
            "state_before": {"step": self.step, "weight": self.weight,
                             "velocity": self.velocity},
            "optimizer": {"learning_rate": self.learning_rate, "momentum": self.momentum},
            "token_basis": self.token_basis,
            "manifest_digest": self.manifest_digest,
            "expected": list(self.expected),
            "partition": [
                {"part_id": part_id, "device": batch.device,
                 "sample_keys": list(sample.key for sample in batch.samples)}
                for part_id, batch in enumerate(self.batches)
            ],
            "samples": [
                {"key": sample.key, "values": list(sample.values),
                 "targets": list(sample.targets), "valid": list(sample.valid),
                 "payload_digest": entry.payload_digest}
                for sample, entry in zip(self.samples, self.manifest)
            ],
        }

    @property
    def digest(self) -> str:
        return sha256_hex(canonical_json(self.canonical_dict()))

    def to_json(self) -> str:
        return canonical_json(self.canonical_dict())

    @classmethod
    def from_canonical(cls, body: str | dict[str, Any]) -> "ExperimentConfig":
        data = json.loads(body) if isinstance(body, str) else body
        if data.get("schema") != SCHEMA_VERSION:
            raise ValueError("unrecognized experiment config schema")
        samples = tuple(Sequence(item["key"], tuple(item["values"]),
                                 tuple(item["targets"]), tuple(item["valid"]))
                        for item in data["samples"])
        by_key = {sample.key: sample for sample in samples}
        batches = tuple(
            Microbatch(part["device"],
                       tuple(by_key[key] for key in part["sample_keys"]))
            for part in data["partition"]
        )
        state = data["state_before"]
        optimizer = data["optimizer"]
        manifest = tuple(ManifestEntry(item["key"], item["payload_digest"],
                                       by_key[item["key"]].values,
                                       by_key[item["key"]].targets,
                                       by_key[item["key"]].valid)
                         for item in data["samples"])
        return cls(batch_id=data["batch_id"], samples=samples, batches=batches,
                   learning_rate=optimizer["learning_rate"],
                   momentum=optimizer["momentum"], weight=state["weight"],
                   step=state["step"], velocity=state["velocity"],
                   token_basis=data["token_basis"], experiment=data["experiment"],
                   model_kind=data["model_kind"],
                   expected=tuple(data["expected"]), manifest=manifest)

    @classmethod
    def from_json(cls, body: str) -> "ExperimentConfig":
        return cls.from_canonical(body)

    def diff_from(self, other: "ExperimentConfig") -> dict[str, Any]:
        """Leaf differences between this config and ``other``."""
        return diff_canonical(self.canonical_dict(), other.canonical_dict())


@dataclass(frozen=True)
class Provenance:
    """Audit claim attached to one contribution."""

    experiment: str
    config_digest: str
    model_kind: str
    model_step: int
    model_weight: float
    velocity: float
    token_basis: str
    manifest_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return canonical_json(self.to_dict())

    @classmethod
    def from_json(cls, body: str) -> "Provenance":
        return cls(**json.loads(body))


@dataclass(frozen=True)
class ProvenancedContribution:
    """A micro-batch contribution carrying its full provenance claim."""

    batch_id: str
    part_id: int
    stats: LocalStats
    provenance: Provenance

    @property
    def digest(self) -> str:
        """Content digest of the stats, identical algorithm to Contribution."""
        return sha256_hex(canonical_json(asdict(self.stats)))

    def as_legacy(self) -> Contribution:
        return Contribution(self.batch_id, self.part_id, self.stats)


def make_contribution(config: ExperimentConfig, part_id: int,
                      stats: LocalStats | None = None) -> ProvenancedContribution:
    """Build the authoritative contribution for ``config``'s ``part_id``."""
    if part_id not in config.expected:
        raise ValueError("part_id not expected by experiment config")
    part_stats = stats if stats is not None else evaluate_with_basis(
        config.batches[part_id], config.weight, config.token_basis)
    provenance = Provenance(
        experiment=config.experiment,
        config_digest=config.digest,
        model_kind=config.model_kind,
        model_step=config.step,
        model_weight=config.weight,
        velocity=config.velocity,
        token_basis=config.token_basis,
        manifest_digest=config.manifest_digest,
    )
    return ProvenancedContribution(config.batch_id, part_id, part_stats, provenance)


def momentum_reference(config: ExperimentConfig) -> dict[str, Any]:
    """Correct-source complete-batch reference including momentum.

    Mirrors :func:`adc011.training.advance` over one whole-batch microbatch
    evaluated at the config's starting model state and token basis.
    """
    whole = (Microbatch(0, config.samples),)
    stats = (evaluate_with_basis(whole[0], config.weight, config.token_basis),)
    cycle = apply_cycle(stats, config.weight, 0.0)
    velocity_after = config.momentum * config.velocity + cycle.gradient
    weight_after = config.weight - config.learning_rate * velocity_after
    return {"step_before": config.step, "weight_before": config.weight,
            "velocity_before": config.velocity, "step_after": config.step + 1,
            "weight_after": weight_after, "velocity_after": velocity_after,
            "divisor": cycle.divisor, "gradient": cycle.gradient,
            "loss": cycle.loss}


@dataclass(frozen=True)
class StepCommit:
    """Atomic result of a completed step: assembled update + optimizer transition."""

    batch_id: str
    attempt: int
    config_digest: str
    update: Update
    step_before: int
    weight_before: float
    velocity_before: float
    step_after: int
    weight_after: float
    velocity_after: float
    reference_weight_after: float
    reference_velocity_after: float
    reference_divisor: int
    verification_error: float
    verified: bool

    @property
    def after(self) -> float:
        """Parameter after the momentum optimizer step."""
        return self.weight_after

    @property
    def before(self) -> float:
        return self.weight_before

    @property
    def gradient(self) -> float:
        return self.update.gradient

    @property
    def divisor(self) -> int:
        return self.update.divisor

    @property
    def loss(self) -> float | None:
        return self.update.loss

    @property
    def parts(self) -> tuple[LocalStats, ...]:
        return self.update.parts


def _stats_from_json(body: str) -> LocalStats:
    value = json.loads(body)
    return LocalStats(value["device"], tuple(value["sample_keys"]),
                      value["token_count"], value["loss_sum"],
                      value["gradient_sum"])


def _update_from_json(body: str) -> Update:
    value = json.loads(body)
    parts = tuple(LocalStats(part["device"], tuple(part["sample_keys"]),
                             part["token_count"], part["loss_sum"],
                             part["gradient_sum"])
                  for part in value["parts"])
    return Update(value["before"], value["after"], value["loss"],
                  value["divisor"], value["gradient"], parts)


def commit_to_json(commit: StepCommit) -> str:
    return canonical_json({
        "batch_id": commit.batch_id,
        "attempt": commit.attempt,
        "config_digest": commit.config_digest,
        "update": asdict(commit.update),
        "step_before": commit.step_before,
        "weight_before": commit.weight_before,
        "velocity_before": commit.velocity_before,
        "step_after": commit.step_after,
        "weight_after": commit.weight_after,
        "velocity_after": commit.velocity_after,
        "reference_weight_after": commit.reference_weight_after,
        "reference_velocity_after": commit.reference_velocity_after,
        "reference_divisor": commit.reference_divisor,
        "verification_error": commit.verification_error,
        "verified": commit.verified,
    })


def commit_from_json(body: str) -> StepCommit:
    value = json.loads(body)
    return StepCommit(
        batch_id=value["batch_id"], attempt=value["attempt"],
        config_digest=value["config_digest"], update=_update_from_json(
            canonical_json(value["update"])),
        step_before=value["step_before"], weight_before=value["weight_before"],
        velocity_before=value["velocity_before"], step_after=value["step_after"],
        weight_after=value["weight_after"], velocity_after=value["velocity_after"],
        reference_weight_after=value["reference_weight_after"],
        reference_velocity_after=value["reference_velocity_after"],
        reference_divisor=value["reference_divisor"],
        verification_error=value["verification_error"], verified=value["verified"])


class ProvenanceCoordinator:
    """File-backed coordinator that binds every submission to an experiment config.

    One instance owns one ``(batch_id, attempt)`` step.  All admission,
    assembly, reference verification and the parameter/momentum commit happen
    in a single SQLite transaction; a conflict raises and rolls the admission
    back while a durable rejection record is written in its own transaction
    for audit and recovery accounting.
    """

    def __init__(self, db_path: str | Path, config: ExperimentConfig,
                 attempt: int = 0):
        if str(db_path) == ":memory:":
            raise ValueError("provenance coordinator requires a file-backed database")
        if not isinstance(config, ExperimentConfig):
            raise TypeError("config must be an ExperimentConfig")
        if attempt < 0:
            raise ValueError("attempt must be nonnegative")
        self.db_path = str(db_path)
        self.config = config
        self.attempt = attempt
        self.batch_id = config.batch_id
        self.config_digest = config.digest
        self._ensure_schema()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT config_digest, config_json, status FROM prov_batches "
                "WHERE batch_id=? AND attempt=?", (self.batch_id, attempt)).fetchone()
            if row is None:
                connection.execute(
                    "INSERT INTO prov_batches(batch_id, attempt, config_digest, "
                    "experiment, config_json, status, created_at) VALUES (?,?,?,?,?,?,?)",
                    (self.batch_id, attempt, self.config_digest, config.experiment,
                     config.to_json(), "open", utc_now()))
            elif row[0] != self.config_digest:
                stored = ExperimentConfig.from_json(row[1])
                differences = stored.diff_from(config)
                raise ConfigurationConflictError(
                    f"batch {self.batch_id!r} attempt {attempt} is bound to a different "
                    f"experiment configuration",
                    batch_id=self.batch_id, expected_digest=row[0],
                    submitted_digest=self.config_digest, differences=differences,
                    reason="reopen_config_mismatch")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    def _ensure_schema(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS prov_batches (
                    batch_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    config_digest TEXT NOT NULL,
                    experiment TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL,
                    committed_at TEXT,
                    commit_json TEXT,
                    PRIMARY KEY (batch_id, attempt)
                );
                CREATE TABLE IF NOT EXISTS prov_contributions (
                    batch_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    part_id INTEGER NOT NULL,
                    stats_digest TEXT NOT NULL,
                    config_digest TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    stats_json TEXT NOT NULL,
                    admitted_at TEXT NOT NULL,
                    PRIMARY KEY (batch_id, attempt, part_id)
                );
                CREATE TABLE IF NOT EXISTS prov_rejections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    part_id INTEGER,
                    reason TEXT NOT NULL,
                    expected_config_digest TEXT,
                    submitted_config_digest TEXT,
                    differences_json TEXT,
                    stats_digest TEXT,
                    provenance_json TEXT,
                    rejected_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_prov_rejections_batch
                    ON prov_rejections(batch_id, attempt);
                """)

    # ------------------------------------------------------------------ submit

    def submit(self, contribution: ProvenancedContribution) -> StepCommit | None:
        if not isinstance(contribution, ProvenancedContribution):
            if isinstance(contribution, Contribution):
                raise TypeError(
                    "ProvenanceCoordinator.submit requires a ProvenancedContribution; "
                    "build one with make_contribution(config, part_id) or attach "
                    "Provenance to a Contribution")
            raise TypeError("contribution must be a ProvenancedContribution")
        if contribution.batch_id != self.batch_id:
            raise ValueError("contribution batch_id does not match coordinator")
        if contribution.part_id not in self.config.expected:
            raise ValueError("contribution part_id not expected by config")
        provenance = contribution.provenance

        connection = self._connect()
        connection_closed = False

        def close_connection() -> None:
            nonlocal connection_closed
            if not connection_closed:
                connection.close()
                connection_closed = True

        try:
            connection.execute("BEGIN IMMEDIATE")
            batch = connection.execute(
                "SELECT status, config_digest, commit_json FROM prov_batches "
                "WHERE batch_id=? AND attempt=?",
                (self.batch_id, self.attempt)).fetchone()
            if batch is None:  # pragma: no cover - constructor always creates
                raise ProvenanceError("batch attempt missing from durable state")
            status, expected_digest, commit_json = batch

            existing = connection.execute(
                "SELECT stats_digest FROM prov_contributions "
                "WHERE batch_id=? AND attempt=? AND part_id=?",
                (self.batch_id, self.attempt, contribution.part_id)).fetchone()

            conflict = self._detect_conflict(contribution, provenance,
                                             expected_digest, existing)
            if conflict is not None:
                reason, differences, submitted_digest = conflict
                connection.rollback()
                # Release the write lock before the journal's own transaction.
                close_connection()
                self._record_rejection(contribution, reason, expected_digest,
                                       submitted_digest, differences)
                raise ConfigurationConflictError(
                    f"rejected {reason} for batch {self.batch_id!r} part "
                    f"{contribution.part_id}",
                    batch_id=self.batch_id, part_id=contribution.part_id,
                    expected_digest=expected_digest,
                    submitted_digest=submitted_digest or provenance.config_digest,
                    differences=differences, reason=reason)

            if status == "committed":
                if existing is not None and existing[0] == contribution.digest:
                    return commit_from_json(commit_json)  # identical resend, idempotent
                raise BatchStateError(
                    f"batch {self.batch_id!r} attempt {self.attempt} is already committed")
            if status == "aborted":
                raise BatchStateError(
                    f"batch {self.batch_id!r} attempt {self.attempt} was aborted")

            if existing is not None:
                # Identical content resend of an admitted, not-yet-committed part.
                return None

            stats_json = canonical_json(asdict(contribution.stats))
            connection.execute(
                "INSERT INTO prov_contributions(batch_id, attempt, part_id, "
                "stats_digest, config_digest, provenance_json, stats_json, admitted_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (self.batch_id, self.attempt, contribution.part_id,
                 contribution.digest, provenance.config_digest,
                 provenance.to_json(), stats_json, utc_now()))

            rows = connection.execute(
                "SELECT part_id, stats_json FROM prov_contributions "
                "WHERE batch_id=? AND attempt=?",
                (self.batch_id, self.attempt)).fetchall()
            if len(rows) != len(self.config.expected):
                connection.commit()
                return None

            commit = self._build_commit(rows)
            connection.execute(
                "UPDATE prov_batches SET status='committed', committed_at=?, "
                "commit_json=? WHERE batch_id=? AND attempt=?",
                (utc_now(), commit_to_json(commit), self.batch_id, self.attempt))
            connection.commit()
            return commit
        except ConfigurationConflictError:
            raise
        except Exception:
            if not connection_closed:
                connection.rollback()
            raise
        finally:
            close_connection()

    def _detect_conflict(self, contribution: ProvenancedContribution,
                         provenance: Provenance, expected_digest: str,
                         existing: tuple[str] | None) -> tuple[str, dict, str | None] | None:
        """Return ``(reason, differences, submitted_digest)`` or ``None``."""
        if provenance.config_digest != expected_digest:
            claimed = {
                "experiment": provenance.experiment,
                "model_kind": provenance.model_kind,
                "state_before": {"step": provenance.model_step,
                                 "weight": provenance.model_weight,
                                 "velocity": provenance.velocity},
                "token_basis": provenance.token_basis,
                "manifest_digest": provenance.manifest_digest,
            }
            authoritative = self.config.canonical_dict()
            differences = diff_canonical(
                {"experiment": authoritative["experiment"],
                 "model_kind": authoritative["model_kind"],
                 "state_before": authoritative["state_before"],
                 "token_basis": authoritative["token_basis"],
                 "manifest_digest": authoritative["manifest_digest"]},
                claimed)
            differences["config_digest"] = {
                "expected": expected_digest, "submitted": provenance.config_digest}
            return ("config_conflict", differences, provenance.config_digest)

        if existing is not None and existing[0] != contribution.digest:
            return ("duplicate_content_conflict",
                    {"stats_digest": {"expected": existing[0],
                                      "submitted": contribution.digest}},
                    provenance.config_digest)

        # Corroborate the provenance claim by recomputing the part from the
        # authoritative source: model state + token basis + sample manifest.
        expected_stats = evaluate_with_basis(
            self.config.batches[contribution.part_id], self.config.weight,
            self.config.token_basis)
        if not stats_equal(contribution.stats, expected_stats):
            return ("stats_source_mismatch",
                    {"stats": {"expected": _stats_brief(expected_stats),
                               "submitted": _stats_brief(contribution.stats)}},
                    provenance.config_digest)
        return None

    def _build_commit(self, rows: list[tuple[int, str]]) -> StepCommit:
        parts_by_id = {part_id: _stats_from_json(body) for part_id, body in rows}
        parts = tuple(parts_by_id[part_id] for part_id in self.config.expected)
        update = apply_cycle(parts, self.config.weight,
                             self.config.learning_rate)
        reference = momentum_reference(self.config)
        velocity_after = (self.config.momentum * self.config.velocity
                         + update.gradient)
        weight_after = self.config.weight - self.config.learning_rate * velocity_after
        err_weight = abs(weight_after - reference["weight_after"])
        err_velocity = abs(velocity_after - reference["velocity_after"])
        err = max(err_weight, err_velocity,
                  abs(update.divisor - reference["divisor"]))
        scale = max(1.0, abs(reference["weight_after"]),
                    abs(reference["velocity_after"]))
        if err > STATS_TOL * scale and err > 1e-10:
            raise ReferenceVerificationError(
                f"assembled step diverges from correct-source reference: "
                f"weight_error={err_weight!r} velocity_error={err_velocity!r} "
                f"divisor={update.divisor} vs {reference['divisor']}")
        return StepCommit(
            batch_id=self.batch_id, attempt=self.attempt,
            config_digest=self.config_digest, update=update,
            step_before=self.config.step, weight_before=self.config.weight,
            velocity_before=self.config.velocity,
            step_after=self.config.step + 1, weight_after=weight_after,
            velocity_after=velocity_after,
            reference_weight_after=reference["weight_after"],
            reference_velocity_after=reference["velocity_after"],
            reference_divisor=reference["divisor"],
            verification_error=err, verified=True)

    def _record_rejection(self, contribution: ProvenancedContribution, reason: str,
                          expected_digest: str, submitted_digest: str | None,
                          differences: dict[str, Any]) -> None:
        """Durable audit record written in its own committed transaction."""
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO prov_rejections(batch_id, attempt, part_id, reason, "
                "expected_config_digest, submitted_config_digest, differences_json, "
                "stats_digest, provenance_json, rejected_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (self.batch_id, self.attempt, contribution.part_id, reason,
                 expected_digest, submitted_digest,
                 canonical_json(differences), contribution.digest,
                 contribution.provenance.to_json(), utc_now()))

    # ------------------------------------------------------------- inspection

    def received_ids(self) -> tuple[int, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT part_id FROM prov_contributions WHERE batch_id=? AND attempt=? "
                "ORDER BY part_id", (self.batch_id, self.attempt)).fetchall()
        return tuple(row[0] for row in rows)

    def result(self) -> StepCommit | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT commit_json FROM prov_batches WHERE batch_id=? AND attempt=?",
                (self.batch_id, self.attempt)).fetchone()
        return commit_from_json(row[0]) if row and row[0] else None

    def status(self) -> str:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT status FROM prov_batches WHERE batch_id=? AND attempt=?",
                (self.batch_id, self.attempt)).fetchone()
        return row[0] if row else "missing"

    def provenance_of(self, part_id: int) -> Provenance | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT provenance_json FROM prov_contributions "
                "WHERE batch_id=? AND attempt=? AND part_id=?",
                (self.batch_id, self.attempt, part_id)).fetchone()
        return Provenance.from_json(row[0]) if row else None

    def contribution_record(self, part_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT stats_json, provenance_json, stats_digest, admitted_at "
                "FROM prov_contributions WHERE batch_id=? AND attempt=? AND part_id=?",
                (self.batch_id, self.attempt, part_id)).fetchone()
        if row is None:
            return None
        stats = _stats_from_json(row[0])
        provenance = Provenance.from_json(row[1])
        return {"part_id": part_id, "stats_digest": row[2], "admitted_at": row[3],
                "device": stats.device, "sample_keys": list(stats.sample_keys),
                "token_count": stats.token_count, "loss_sum": stats.loss_sum,
                "gradient_sum": stats.gradient_sum,
                "provenance": provenance.to_dict()}

    def rejections(self) -> tuple[dict[str, Any], ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT part_id, reason, expected_config_digest, "
                "submitted_config_digest, differences_json, stats_digest, "
                "provenance_json, rejected_at FROM prov_rejections "
                "WHERE batch_id=? AND attempt=? ORDER BY id",
                (self.batch_id, self.attempt)).fetchall()
        return tuple({
            "part_id": row[0], "reason": row[1],
            "expected_config_digest": row[2], "submitted_config_digest": row[3],
            "differences": json.loads(row[4]) if row[4] else {},
            "stats_digest": row[5],
            "provenance": Provenance.from_json(row[6]).to_dict() if row[6] else None,
            "rejected_at": row[7],
        } for row in rows)

    def audit(self) -> dict[str, Any]:
        """Full per-submission lineage report for this attempt."""
        commit = self.result()
        return {
            "batch_id": self.batch_id,
            "attempt": self.attempt,
            "status": self.status(),
            "config_digest": self.config_digest,
            "experiment": self.config.experiment,
            "config": self.config.canonical_dict(),
            "received_ids": list(self.received_ids()),
            "submissions": [self.contribution_record(part_id)
                            for part_id in self.config.expected
                            if self.contribution_record(part_id) is not None],
            "rejections": list(self.rejections()),
            "commit": commit_to_json(commit) if commit else None,
        }

    def abort(self, reason: str = "operator_abort") -> None:
        """Mark the open attempt aborted; no commit or state transition occurs."""
        with self._connect() as connection:
            connection.execute(
                "UPDATE prov_batches SET status='aborted' "
                "WHERE batch_id=? AND attempt=? AND status='open'",
                (self.batch_id, self.attempt))
            connection.execute(
                "INSERT INTO prov_rejections(batch_id, attempt, part_id, reason, "
                "expected_config_digest, submitted_config_digest, differences_json, "
                "stats_digest, provenance_json, rejected_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (self.batch_id, self.attempt, None, f"attempt_aborted:{reason}",
                 self.config_digest, None, None, None, None, utc_now()))

    @staticmethod
    def next_attempt(db_path: str | Path, batch_id: str) -> int:
        """Return the next unused attempt number for ``batch_id`` in the DB."""
        connection = sqlite3.connect(str(db_path), timeout=10)
        try:
            row = connection.execute(
                "SELECT COALESCE(MAX(attempt), -1) FROM prov_batches WHERE batch_id=?",
                (batch_id,)).fetchone()
            return int(row[0]) + 1
        finally:
            connection.close()


DurableProvenanceCoordinator = ProvenanceCoordinator


def _stats_brief(stats: LocalStats) -> dict[str, Any]:
    return {"device": stats.device, "sample_keys": list(stats.sample_keys),
            "token_count": stats.token_count, "loss_sum": stats.loss_sum,
            "gradient_sum": stats.gradient_sum}


def database_audit(db_path: str | Path) -> dict[str, Any]:
    """Inspect every batch/attempt and its lineage from a reopened process."""
    connection = sqlite3.connect(str(db_path), timeout=10)
    try:
        batches = connection.execute(
            "SELECT batch_id, attempt, config_digest, experiment, status, "
            "created_at, committed_at, commit_json FROM prov_batches "
            "ORDER BY batch_id, attempt").fetchall()
        report = []
        for batch_id, attempt, digest, experiment, status, created, committed, commit in batches:
            admitted = connection.execute(
                "SELECT COUNT(*) FROM prov_contributions WHERE batch_id=? AND attempt=?",
                (batch_id, attempt)).fetchone()[0]
            rejected = connection.execute(
                "SELECT COUNT(*) FROM prov_rejections WHERE batch_id=? AND attempt=?",
                (batch_id, attempt)).fetchone()[0]
            report.append({
                "batch_id": batch_id, "attempt": attempt, "config_digest": digest,
                "experiment": experiment, "status": status, "created_at": created,
                "committed_at": committed, "admitted": admitted,
                "rejections": rejected,
                "commit": json.loads(commit) if commit else None,
            })
        return {"db_path": str(db_path), "batches": report}
    finally:
        connection.close()

