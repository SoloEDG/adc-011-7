"""ADC-011 feature iteration benchmark: provenance coordinator at 100 contributions.

Compares three admission paths on the same fixed 100-sample load:

* ``memory``      : in-process :class:`adc011.submission.Coordinator` (baseline)
* ``durable``     : SQLite :class:`adc011.durable.DurableCoordinator` (micro-batch
                    id + resend digest checks only)
* ``provenance``  : :class:`adc011.provenance.ProvenanceCoordinator` (config-bound
                    lineage, source recomputation, atomic parameter+momentum commit)

Metrics requested by the task:

* acceptance latency (whole 100-part step median + per-submit percentiles);
* persistent volume (SQLite file bytes + stored text bytes + rows);
* recovery cost after a cross-configuration rejection, using one fixed
  out-of-order sequence with a wrong-config contribution injected at a
  deterministic victim part.

Run: ``python3 bench_provenance.py``
"""
from __future__ import annotations

import json
import math
import random
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

from adc011.batching import Microbatch
from adc011.durable import DurableCoordinator
from adc011.loss import evaluate
from adc011.provenance import (
    ConfigurationConflictError,
    ExperimentConfig,
    ProvenanceCoordinator,
    database_audit,
    make_contribution,
)
from adc011.sequences import Sequence
from adc011.submission import Contribution, Coordinator
from adc011.validation import full_batch

N_CONTRIBUTIONS = 100
LOAD_REPEATS = 7
CONFLICT_REPEATS = 5
CONFLICT_SEED = 12091209
REFERENCE_TOL = 1e-12


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def pct_summary(values: list[float]) -> dict[str, float]:
    return {"p50_ms": percentile(values, 0.50),
            "p95_ms": percentile(values, 0.95),
            "p99_ms": percentile(values, 0.99),
            "max_ms": max(values) if values else 0.0}


def build_load():
    samples = tuple(
        Sequence(f"sample-{index}", (1.0, 2.0), (2.0, 4.0),
                 (True, index % 3 != 0))
        for index in range(N_CONTRIBUTIONS))
    batches = tuple(Microbatch(index % 4, (sample,))
                    for index, sample in enumerate(samples))
    expected = tuple(range(N_CONTRIBUTIONS))
    reference = full_batch(samples, 1.0, 0.05)
    legacy_parts = tuple(Contribution("step", index, evaluate(batches[index], 1.0))
                         for index in range(N_CONTRIBUTIONS))
    config_a = ExperimentConfig(
        "step", samples, batches, learning_rate=0.05, momentum=0.0,
        weight=1.0, experiment="exp-correct-source")
    # A second experiment configuration reusing the same batch_id and part
    # ids but evaluated at a different model state.
    config_b = ExperimentConfig(
        "step", samples, batches, learning_rate=0.05, momentum=0.0,
        weight=2.0, experiment="exp-other-model-state")
    provenance_parts = tuple(make_contribution(config_a, index)
                             for index in range(N_CONTRIBUTIONS))
    return {
        "samples": samples, "batches": batches, "expected": expected,
        "reference": reference, "legacy_parts": legacy_parts,
        "config_a": config_a, "config_b": config_b,
        "provenance_parts": provenance_parts,
    }


def db_volume(db_path: Path, tables: tuple[str, ...]) -> dict[str, int]:
    import sqlite3
    connection = sqlite3.connect(str(db_path))
    try:
        rows = 0
        text_bytes = 0
        for table in tables:
            rows += connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            columns = connection.execute(f"PRAGMA table_info({table})").fetchall()
            text_columns = [column[1] for column in columns
                            if (column[2] or "").upper() == "TEXT"]
            for column in text_columns:
                text_bytes += connection.execute(
                    f"SELECT COALESCE(SUM(LENGTH({column})), 0) FROM {table}").fetchone()[0]
        page_count = connection.execute("PRAGMA page_count").fetchone()[0]
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]
    finally:
        connection.close()
    return {"db_file_bytes": db_path.stat().st_size,
            "db_pages_bytes": page_count * page_size,
            "stored_text_bytes": int(text_bytes), "table_rows": rows}


# ---------------------------------------------------------------- load arms

def load_memory(load) -> dict:
    totals, submit_samples = [], []
    peak = 0
    tracemalloc.start()
    for _ in range(LOAD_REPEATS):
        timings: list[float] = []
        start = time.perf_counter()
        coordinator = Coordinator("step", load["expected"], 1.0, 0.05)
        for part in reversed(load["legacy_parts"]):
            tick = time.perf_counter()
            coordinator.submit(part)
            timings.append((time.perf_counter() - tick) * 1000)
        totals.append((time.perf_counter() - start) * 1000)
        submit_samples.extend(timings)
        assert abs(coordinator.result().after - load["reference"].after) < REFERENCE_TOL
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {"total_ms_runs": totals, "total_ms_median": statistics.median(totals),
            "submit_ms": pct_summary(submit_samples),
            "peak_traced_bytes": peak, "db_file_bytes": 0,
            "stored_text_bytes": 0, "table_rows": 0}


def load_durable(load) -> dict:
    totals, submit_samples = [], []
    volume = {}
    peak = 0
    tracemalloc.start()
    for _ in range(LOAD_REPEATS):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "step.db"
            timings: list[float] = []
            start = time.perf_counter()
            coordinator = DurableCoordinator(db, "step", load["expected"], 1.0, 0.05)
            for part in reversed(load["legacy_parts"]):
                tick = time.perf_counter()
                coordinator.submit(part)
                timings.append((time.perf_counter() - tick) * 1000)
            totals.append((time.perf_counter() - start) * 1000)
            submit_samples.extend(timings)
            assert abs(coordinator.result().after - load["reference"].after) < REFERENCE_TOL
            reopened = DurableCoordinator(db, "step", load["expected"], 1.0, 0.05)
            assert reopened.result() == coordinator.result()
            volume = db_volume(db, ("batches", "contributions"))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {"total_ms_runs": totals, "total_ms_median": statistics.median(totals),
            "submit_ms": pct_summary(submit_samples),
            "peak_traced_bytes": peak, **volume}


def load_provenance(load) -> dict:
    totals, submit_samples = [], []
    volume = {}
    max_error = 0.0
    peak = 0
    tracemalloc.start()
    for _ in range(LOAD_REPEATS):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "prov.db"
            coordinator = ProvenanceCoordinator(db, load["config_a"])
            timings: list[float] = []
            start = time.perf_counter()
            for part in reversed(load["provenance_parts"]):
                tick = time.perf_counter()
                commit = coordinator.submit(part)
                timings.append((time.perf_counter() - tick) * 1000)
            totals.append((time.perf_counter() - start) * 1000)
            submit_samples.extend(timings)
            commit = coordinator.result()
            assert commit is not None and commit.verified
            max_error = max(max_error, commit.verification_error)
            assert abs(commit.after - load["reference"].after) < REFERENCE_TOL
            reopened = ProvenanceCoordinator(db, load["config_a"])
            assert reopened.result() == commit
            volume = db_volume(db, ("prov_batches", "prov_contributions",
                                    "prov_rejections"))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return {"total_ms_runs": totals, "total_ms_median": statistics.median(totals),
            "submit_ms": pct_summary(submit_samples),
            "peak_traced_bytes": peak, "max_reference_error": max_error, **volume}


# ------------------------------------------------------- conflict recovery

def shuffled_order() -> list[int]:
    rng = random.Random(CONFLICT_SEED)
    return rng.sample(range(N_CONTRIBUTIONS), N_CONTRIBUTIONS)


def conflict_provenance(load, order: list[int]) -> dict:
    first, victim, rest = order[:50], order[50], order[51:]
    bad_victim = make_contribution(load["config_b"], victim)
    with tempfile.TemporaryDirectory() as directory:
        db = Path(directory) / "prov.db"
        coordinator = ProvenanceCoordinator(db, load["config_a"])
        for part_id in first:
            coordinator.submit(load["provenance_parts"][part_id])
        tick = time.perf_counter()
        rejected = None
        try:
            coordinator.submit(bad_victim)
        except ConfigurationConflictError as error:
            rejected = error
        reject_ms = (time.perf_counter() - tick) * 1000
        assert rejected is not None and rejected.reason == "config_conflict"
        assert coordinator.received_ids() == tuple(sorted(first))
        # Recovery: the authoritative victim then the remaining parts commit.
        tick = time.perf_counter()
        coordinator.submit(load["provenance_parts"][victim])
        for part_id in rest:
            coordinator.submit(load["provenance_parts"][part_id])
        recovery_ms = (time.perf_counter() - tick) * 1000
        tick = time.perf_counter()
        reopened = ProvenanceCoordinator(db, load["config_a"])
        commit = reopened.result()
        assert commit is not None and commit.verified
        assert abs(commit.after - load["reference"].after) < REFERENCE_TOL
        audit = database_audit(db)["batches"][0]
        restart_ms = (time.perf_counter() - tick) * 1000
        assert audit["status"] == "committed" and audit["admitted"] == N_CONTRIBUTIONS
        return {"reject_latency_ms": reject_ms,
                "recovery_submit_ms": recovery_ms,
                "restart_verify_ms": restart_ms,
                "recovery_cost_ms": recovery_ms + restart_ms,
                "rejections_logged": audit["rejections"],
                "db_file_bytes": db.stat().st_size}


def conflict_durable(load, order: list[int], memory: bool = False) -> dict:
    """Baseline gate sequence.

    The wrong-config victim is a *new* part and is silently admitted (the
    baseline has no provenance check).  The authoritative victim resend then
    collides on digest and is rejected; the poisoned part cannot be replaced,
    so recovery is a full rebuild of all 100 contributions.
    """
    first, victim, rest = order[:50], order[50], order[51:]
    bad_victim = Contribution("step", victim, evaluate(load["batches"][victim], 2.0))
    with tempfile.TemporaryDirectory() as directory:
        if memory:
            coordinator = Coordinator("step", load["expected"], 1.0, 0.05)
        else:
            db = Path(directory) / "durable.db"
            coordinator = DurableCoordinator(db, "step", load["expected"], 1.0, 0.05)
        for part_id in first:
            coordinator.submit(load["legacy_parts"][part_id])
        tick = time.perf_counter()
        coordinator.submit(bad_victim)  # silently accepted: the contamination
        contamination_ms = (time.perf_counter() - tick) * 1000
        tick = time.perf_counter()
        late_reject = None
        try:
            coordinator.submit(load["legacy_parts"][victim])
        except ValueError as error:
            late_reject = error
        reject_ms = (time.perf_counter() - tick) * 1000
        assert late_reject is not None and "conflicting duplicate" in str(late_reject)
        # Recovery path: discard the poisoned batch and rebuild from source.
        tick = time.perf_counter()
        if memory:
            rebuilt = Coordinator("step", load["expected"], 1.0, 0.05)
        else:
            rebuild_db = Path(directory) / "rebuild.db"
            rebuilt = DurableCoordinator(rebuild_db, "step", load["expected"], 1.0, 0.05)
        for part in reversed(load["legacy_parts"]):
            rebuilt.submit(part)
        assert abs(rebuilt.result().after - load["reference"].after) < REFERENCE_TOL
        recovery_ms = (time.perf_counter() - tick) * 1000
        volume_bytes = 0 if memory else db.stat().st_size
        return {"contamination_accept_ms": contamination_ms,
                "reject_latency_ms": reject_ms,
                "recovery_cost_ms": recovery_ms,
                "contamination_silently_accepted": True,
                "db_file_bytes": volume_bytes}


def run_conflict_suite(load) -> dict:
    order = shuffled_order()
    arms: dict[str, list[dict]] = {"memory": [], "durable": [], "provenance": []}
    for _ in range(CONFLICT_REPEATS):
        arms["memory"].append(conflict_durable(load, order, memory=True))
        arms["durable"].append(conflict_durable(load, order, memory=False))
        arms["provenance"].append(conflict_provenance(load, order))
    summary = {}
    for name, runs in arms.items():
        keys = ("reject_latency_ms", "recovery_cost_ms")
        summary[name] = {
            "runs": runs,
            **{key + "_median": statistics.median(run[key] for run in runs)
               for key in keys},
        }
        for extra in ("contamination_silently_accepted", "rejections_logged",
                      "db_file_bytes"):
            if extra in runs[0]:
                summary[name][extra] = runs[0][extra]
    return {"order_first_50": order[:50], "victim_part": order[50],
            "repeat_count": CONFLICT_REPEATS, "arms": summary}


def run_benchmark() -> dict:
    load = build_load()
    load_report = {
        "memory": load_memory(load),
        "durable": load_durable(load),
        "provenance": load_provenance(load),
    }
    conflict_report = run_conflict_suite(load)
    return {
        "benchmark": "bench_provenance",
        "contributions": N_CONTRIBUTIONS,
        "load_repeats": LOAD_REPEATS,
        "reference_after": load["reference"].after,
        "token_divisor": load["reference"].divisor,
        "load": load_report,
        "conflict_recovery": conflict_report,
    }


def main() -> None:
    report = run_benchmark()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
