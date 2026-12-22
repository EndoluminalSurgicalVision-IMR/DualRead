#!/usr/bin/env python3
"""Read-only process/PID exhaustion gate for protocol-v2 launches.

The kernel allocates a PID to every task (process or thread), so counting only process leaders
can miss the failure mode that previously produced ``bash: fork: retry``.  This gate reads
``/proc`` without signalling or modifying any process and fails closed before Ray starts.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


def _status(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    try:
        for line in path.read_text(errors="replace").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                result[key] = value.strip()
    except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
        pass  # normal /proc race: a task exited while the snapshot was taken
    return result


def _finite_limit(value: int) -> int | None:
    return None if value in (-1, resource.RLIM_INFINITY) else int(value)


def _read_cgroup_counter(base: Path) -> dict | None:
    current_path, max_path = base / "pids.current", base / "pids.max"
    if not (current_path.is_file() and max_path.is_file()):
        return None
    try:
        current = int(current_path.read_text().strip())
        raw_max = max_path.read_text().strip()
        maximum = None if raw_max == "max" else int(raw_max)
    except (OSError, ValueError):
        return None
    return {"path": str(base), "current": current, "max": maximum,
            "margin": None if maximum is None else maximum - current}


def _cgroup_pids(uid: int) -> dict:
    """Best-effort cgroup-v2 accounting, including ancestors hidden by a PID namespace."""
    root = Path("/sys/fs/cgroup")
    rel = None
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            fields = line.split(":", 2)
            if len(fields) == 3 and fields[0] == "0":
                rel = fields[2].lstrip("/")
                break
    except OSError:
        pass
    base = root / (rel or "")
    hierarchy = []
    cursor = base
    while cursor != root.parent and str(cursor).startswith(str(root)):
        counter = _read_cgroup_counter(cursor)
        if counter is not None:
            hierarchy.append(counter)
        if cursor == root:
            break
        cursor = cursor.parent

    user_counter = next(
        (entry for entry in hierarchy if Path(entry["path"]).name == f"user-{uid}.slice"),
        None,
    )
    finite = [entry for entry in hierarchy if entry["margin"] is not None]
    tightest = min(finite, key=lambda entry: entry["margin"]) if finite else None

    # /proc may be PID-namespaced.  Top-level cgroups are disjoint, so their pids.current sum
    # gives a much better host-wide task count without double counting descendants.
    top_level = []
    try:
        for child in root.iterdir():
            if child.is_dir():
                counter = _read_cgroup_counter(child)
                if counter is not None:
                    top_level.append(counter)
    except OSError:
        pass
    global_current = sum(entry["current"] for entry in top_level) if top_level else None
    return {
        "self": _read_cgroup_counter(base),
        "user": user_counter,
        "hierarchy": hierarchy,
        "tightest_finite_limit": tightest,
        "top_level": top_level,
        "global_current": global_current,
    }


def snapshot() -> dict:
    uid = os.geteuid()
    current_session_id = os.getsid(0)
    user_processes = user_threads = user_zombies = 0
    session_zombies = 0
    global_processes = global_tasks = 0
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        status = _status(proc / "status")
        if not status:
            continue
        global_processes += 1
        try:
            threads = int(status.get("Threads", "1"))
        except ValueError:
            threads = 1
        global_tasks += max(threads, 1)
        uid_fields = status.get("Uid", "").split()
        try:
            effective_uid = int(uid_fields[1]) if len(uid_fields) > 1 else int(uid_fields[0])
        except (ValueError, IndexError):
            continue
        if effective_uid == uid:
            user_processes += 1
            user_threads += max(threads, 1)
            if status.get("State", "").startswith("Z"):
                user_zombies += 1
                try:
                    if os.getsid(int(proc.name)) == current_session_id:
                        session_zombies += 1
                except (ProcessLookupError, PermissionError, OSError, ValueError):
                    pass

    cgroup = _cgroup_pids(uid)
    proc_visible_user_threads = user_threads
    proc_visible_global_tasks = global_tasks
    if cgroup["user"] is not None:
        user_threads = max(user_threads, int(cgroup["user"]["current"]))
    if cgroup["global_current"] is not None:
        global_tasks = max(global_tasks, int(cgroup["global_current"]))

    try:
        pid_max = int(Path("/proc/sys/kernel/pid_max").read_text().strip())
    except (OSError, ValueError):
        pid_max = None
    soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    soft_finite, hard_finite = _finite_limit(soft), _finite_limit(hard)
    return {
        "effective_uid": uid,
        "user_processes": user_processes,
        "user_threads": user_threads,
        "user_threads_proc_visible": proc_visible_user_threads,
        "user_zombies": user_zombies,
        "session_zombies": session_zombies,
        "current_session_id": current_session_id,
        "global_processes": global_processes,
        "global_tasks": global_tasks,
        "global_tasks_proc_visible": proc_visible_global_tasks,
        "pid_namespace_limited": (
            user_threads > proc_visible_user_threads or global_tasks > proc_visible_global_tasks),
        "kernel_pid_max": pid_max,
        "kernel_pid_margin": None if pid_max is None else pid_max - global_tasks,
        "rlimit_nproc_soft": soft_finite,
        "rlimit_nproc_hard": hard_finite,
        "rlimit_nproc_soft_margin": None if soft_finite is None else soft_finite - user_threads,
        "cgroup_pids": cgroup,
    }


def _non_zombie_failures(snap: dict, *, max_user_threads: int,
                         max_global_tasks: int, min_pid_margin: int) -> list[str]:
    """Evaluate all limits that remain immediate (they never receive a grace period)."""
    failures: list[str] = []
    for key, maximum in (
        ("user_threads", max_user_threads),
        ("global_tasks", max_global_tasks),
    ):
        value = snap.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            failures.append(f"{key}=missing_or_invalid")
        elif value > maximum:
            failures.append(f"{key}={value} > {maximum}")

    cgroup = snap.get("cgroup_pids")
    if not isinstance(cgroup, dict):
        failures.append("cgroup_pids=missing_or_invalid")
        cgroup_margin = None
    else:
        tightest = cgroup.get("tightest_finite_limit")
        if tightest is not None and not isinstance(tightest, dict):
            failures.append("cgroup_pids.tightest_finite_limit=invalid")
            cgroup_margin = None
        else:
            cgroup_margin = (tightest or {}).get("margin")

    for name, margin in (
        ("kernel_pid_margin", snap.get("kernel_pid_margin")),
        ("rlimit_nproc_soft_margin", snap.get("rlimit_nproc_soft_margin")),
        ("cgroup_pid_margin", cgroup_margin),
    ):
        if margin is not None and (isinstance(margin, bool) or not isinstance(margin, int)):
            failures.append(f"{name}=invalid")
        elif margin is not None and margin < min_pid_margin:
            failures.append(f"{name}={margin} < {min_pid_margin}")
    return failures


def _zombie_count(snap: dict) -> tuple[int | None, str | None]:
    value = snap.get("user_zombies")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None, "user_zombies=missing_or_invalid"
    return value, None


def evaluate_gate(*, label: str, max_user_threads: int = 40_000,
                  max_global_tasks: int = 50_000, min_pid_margin: int = 10_000,
                  zombie_rechecks: int = 3, zombie_recheck_interval: float = 1.0,
                  snapshot_fn: Callable[[], dict] = snapshot,
                  sleep_fn: Callable[[float], None] = time.sleep) -> dict:
    """Evaluate process safety with a grace period limited strictly to zombies.

    An initial zombie count greater than zero is sampled again up to
    ``zombie_rechecks`` times.  A later zero is a transient PASS.  Zombies fail
    only if every permitted snapshot remains non-zero.  In contrast, process,
    thread, and PID-headroom failures on *any* snapshot fail immediately and do
    not consume the remaining zombie grace period.

    ``snapshot_fn`` and ``sleep_fn`` are injectable to make the state machine
    deterministic and pure CPU in tests.
    """
    if zombie_rechecks < 0:
        raise ValueError("zombie_rechecks must be >= 0")
    if zombie_recheck_interval < 0:
        raise ValueError("zombie_recheck_interval must be >= 0")

    snapshots: list[dict] = []
    zombie_history: list[dict] = []
    failures: list[str] = []
    transient_zombies_seen = False
    recheck_outcome = "not_needed"

    def take_snapshot(attempt: int) -> tuple[dict | None, int | None]:
        try:
            snap = snapshot_fn()
        except Exception as exc:  # noqa: BLE001 - audit report must fail closed on probe errors
            failures.append(f"snapshot_error[{attempt}]={type(exc).__name__}: {exc}")
            zombie_history.append({"attempt": attempt, "user_zombies": None})
            return None, None
        if not isinstance(snap, dict):
            failures.append(f"snapshot_error[{attempt}]=non_dict")
            zombie_history.append({"attempt": attempt, "user_zombies": None})
            return None, None
        snapshots.append(snap)
        count, zombie_error = _zombie_count(snap)
        zombie_history.append({"attempt": attempt, "user_zombies": count})
        if zombie_error:
            failures.append(zombie_error)
        failures.extend(_non_zombie_failures(
            snap,
            max_user_threads=max_user_threads,
            max_global_tasks=max_global_tasks,
            min_pid_margin=min_pid_margin,
        ))
        return snap, count

    current, zombies = take_snapshot(0)
    if current is not None and not failures and zombies is not None and zombies > 0:
        recheck_outcome = "pending"
        for attempt in range(1, zombie_rechecks + 1):
            sleep_fn(zombie_recheck_interval)
            current, zombies = take_snapshot(attempt)
            if failures:
                recheck_outcome = "aborted_by_immediate_failure"
                break
            if zombies == 0:
                transient_zombies_seen = True
                recheck_outcome = "transient_cleared"
                break
        else:
            recheck_outcome = "persistent"
            history = [entry["user_zombies"] for entry in zombie_history]
            failures.append(
                f"user_zombies persisted across {len(history)} snapshots: {history}")
    elif current is not None and failures:
        recheck_outcome = "not_attempted_due_to_immediate_failure"
    elif current is None:
        recheck_outcome = "snapshot_failed"

    # With zero configured rechecks, an initial zombie is persistent by definition.
    if (current is not None and not failures and zombies is not None and zombies > 0
            and zombie_rechecks == 0):
        recheck_outcome = "persistent"
        failures.append(f"user_zombies persisted across 1 snapshots: [{zombies}]")

    return {
        "schema": "process_safety_gate_v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "thresholds": {
            "max_user_threads": max_user_threads,
            "max_global_tasks": max_global_tasks,
            "min_pid_margin": min_pid_margin,
            "max_user_zombies": 0,
            "zombie_rechecks": zombie_rechecks,
            "zombie_recheck_interval_seconds": zombie_recheck_interval,
        },
        # Backward-compatible single snapshot points to the last evaluated state.
        "snapshot": snapshots[-1] if snapshots else None,
        "snapshot_history": snapshots,
        "zombie_history": zombie_history,
        "transient_zombies_seen": transient_zombies_seen,
        "zombie_recheck_outcome": recheck_outcome,
        "failures": failures,
        "status": "PASS" if not failures else "FAIL",
        "actions_taken": [],
    }


def main(argv: list[str] | None = None, *, snapshot_fn: Callable[[], dict] = snapshot,
         sleep_fn: Callable[[float], None] = time.sleep) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-user-threads", type=int, default=40_000)
    ap.add_argument("--max-global-tasks", type=int, default=50_000)
    ap.add_argument("--min-pid-margin", type=int, default=10_000)
    ap.add_argument("--zombie-rechecks", type=int, default=3)
    ap.add_argument("--zombie-recheck-interval", type=float, default=1.0)
    ap.add_argument(
        "--zombie-scope", choices=("user", "session"), default="user",
        help=(
            "Scope of the zero-zombie invariant. 'session' is for shared Unix "
            "accounts: foreign-session zombies remain reported and global PID/task "
            "headroom is still enforced, but only this launch session must be zombie-free."
        ),
    )
    args = ap.parse_args(argv)
    if args.zombie_rechecks < 0:
        ap.error("--zombie-rechecks must be >= 0")
    if args.zombie_recheck_interval < 0:
        ap.error("--zombie-recheck-interval must be >= 0")

    effective_snapshot_fn = snapshot_fn
    if args.zombie_scope == "session":
        def session_scoped_snapshot() -> dict:
            snap = snapshot_fn()
            if "session_zombies" not in snap:
                raise RuntimeError("snapshot lacks session_zombies for session-scoped gate")
            snap = dict(snap)
            snap["user_zombies_total_all_sessions"] = snap.get("user_zombies")
            snap["user_zombies"] = snap["session_zombies"]
            return snap
        effective_snapshot_fn = session_scoped_snapshot

    report = evaluate_gate(
        label=args.label,
        max_user_threads=args.max_user_threads,
        max_global_tasks=args.max_global_tasks,
        min_pid_margin=args.min_pid_margin,
        zombie_rechecks=args.zombie_rechecks,
        zombie_recheck_interval=args.zombie_recheck_interval,
        snapshot_fn=effective_snapshot_fn,
        sleep_fn=sleep_fn,
    )
    report["zombie_scope"] = args.zombie_scope
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "PASS" else 9


if __name__ == "__main__":
    raise SystemExit(main())
