"""Tamper-evident, hash-chained audit log (safety invariant #5).

Each entry commits to the previous entry's hash, so any edit/reorder/deletion
of history breaks verification downstream. Append-only JSONL.
"""

import contextlib
import getpass
import hashlib
import json
import os
import random
import socket
import sys
import time
import uuid
from datetime import datetime, timezone

from . import config


def _sha256(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _canonical(obj: dict) -> str:
    # Deterministic serialization so hashes are reproducible across runs/OSes.
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


STALE_AFTER_S = 600.0      # a lock this old is treated as left by a crashed writer (an append takes ms)
LOCK_TIMEOUT_S = 900.0     # > STALE_AFTER_S, so a waiter outlives any lock it may legitimately break
FORK_ACTION = "chain-fork-attestation"


class LockLost(RuntimeError):
    """Our lock file was replaced by another writer before we wrote (it judged us stale)."""


def _lock_path(chain_path=None):
    chain = chain_path or config.AUDIT_CHAIN
    return chain.with_name(chain.stem + ".lock")


def _read_lock(lock) -> str | None:
    try:
        return lock.read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, PermissionError, IsADirectoryError):
        return None


def lock_held(token: str, chain_path=None) -> bool:
    """True iff the lock file still carries `token` (nobody broke and re-took our lock)."""
    return _read_lock(_lock_path(chain_path)) == token


@contextlib.contextmanager
def _chain_lock(chain_path=None, timeout: float | None = None, stale_after: float | None = None):
    """Exclusive lock around "read the last hash + append" (and, via rowshard, around
    read-merge-write of shared JSON files). Yields this holder's unique token.

    History: without a lock two writers read the SAME last hash and both append -- a fork
    (2026-10-07, entries 237/238). The first lock (2026-10) treated any lock older than 30 s
    as abandoned and unlinked it. On Lustre that was too short and racy: a writer stalled
    for >30 s had its live lock deleted, and two waiters could both judge one lock stale and
    the second then deleted the first's NEW lock. Six forks on Cluster-c on 2026-11-23
    (docs/Audit_Chain_Repair_Plan.md) came from this. Fixed 2026-11-30:
      * stale threshold 600 s (timeout 900 s, so waiters outlive a breakable lock);
      * every holder writes a unique token; a stale lock is taken out of the way by an atomic
        RENAME to a private name, and if what we moved is not the lock we judged stale (another
        writer re-took it meanwhile) it is handed back with link() (fails if a lock exists);
      * append() re-checks the token right before writing (lock_held) and retries if lost.
    O_CREAT|O_EXCL and rename are atomic on Lustre (flock is not reliable there)."""
    timeout = LOCK_TIMEOUT_S if timeout is None else timeout
    stale_after = STALE_AFTER_S if stale_after is None else stale_after
    lock = _lock_path(chain_path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    token = f"{os.getpid()}@{socket.gethostname()}#{uuid.uuid4().hex}"
    start = time.time()
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, token.encode())
            os.close(fd)
            break
        except (FileExistsError, PermissionError):
            # PermissionError: Windows reports a lock another process is deleting this way.
            # Waiters only stat() the lock; they open it only once it looks stale, because an
            # open handle blocks the holder's unlink on Windows (and costs a Lustre open).
            try:
                age = time.time() - lock.stat().st_mtime
            except (FileNotFoundError, PermissionError):
                time.sleep(random.uniform(0.005, 0.03))
                continue
            if age > stale_after:
                seen = _read_lock(lock)
                if seen is not None:
                    _break_stale(lock, seen, token)
                continue
            if time.time() - start > timeout:
                raise TimeoutError(f"audit chain lock busy for {timeout}s: {lock} (holder {_read_lock(lock)})")
            time.sleep(random.uniform(0.005, 0.03))
    try:
        yield token
    finally:
        # release only our own lock; if it was broken and re-taken, leave the new holder's alone
        _release(lock, token)


def _release(lock, token: str) -> None:
    for _ in range(300):                        # Windows: unlink fails while a reader has it open
        cur = _read_lock(lock)
        if cur is None and not lock.exists():
            return
        if cur is not None and cur != token:
            return
        try:
            lock.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.01)


def _break_stale(lock, seen: str, token: str) -> None:
    """Move a stale lock out of the way atomically; give it back if it turned out not to be
    the stale one (another writer replaced it between our read and our rename)."""
    grave = lock.with_name(f"{lock.name}.stale-{token.split('#')[-1]}")
    try:
        os.rename(lock, grave)
    except (FileNotFoundError, PermissionError):
        return                                   # someone else moved or released it first
    if _read_lock(grave) != seen:                # we grabbed a live lock: hand it back
        with contextlib.suppress(FileExistsError, FileNotFoundError, PermissionError, OSError):
            os.link(grave, lock)
    with contextlib.suppress(FileNotFoundError, PermissionError):
        grave.unlink()


def _last_hash() -> str | None:
    if not config.AUDIT_CHAIN.exists():
        return None
    last = None
    with config.AUDIT_CHAIN.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                last = line
    return json.loads(last)["entry_hash"] if last else None


def init_chain() -> str:
    """Create the genesis entry if the chain is empty. Idempotent."""
    config.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    existing = _last_hash()
    if existing is not None:
        return existing
    return append("audit", "chain-init", {"note": "genesis"},
                  _prev=config.GENESIS_PREV_HASH)


def append(phase: str, action: str, details: dict | None = None,
           artifact_hashes: dict | None = None, _prev: str | None = None) -> str:
    config.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            with _chain_lock() as token:
                prev = _prev if _prev is not None else (_last_hash() or config.GENESIS_PREV_HASH)
                body = {
                    "prev_hash": prev,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "phase": phase,
                    "action": action,
                    "actor": f"{getpass.getuser()}@{socket.gethostname()}",
                    "details": details or {},
                    "artifact_hashes": artifact_hashes or {},
                }
                entry_hash = _sha256(prev + _canonical(body))
                body["entry_hash"] = entry_hash
                if not lock_held(token):         # broken as stale while we were stalled: redo
                    raise LockLost(token)
                with config.AUDIT_CHAIN.open("a", encoding="utf-8") as f:
                    f.write(_canonical(body) + "\n")
                if _prev is None:
                    _check_parent(entry_hash, prev)
            return entry_hash
        except LockLost:
            print(f"[audit] lock lost before writing ({action}); retry {attempt + 1}", file=sys.stderr, flush=True)
    raise RuntimeError(f"audit append failed: lock lost 5 times ({action})")


def _check_parent(entry_hash: str, prev: str, tail: int = 64) -> None:
    """Fork detector: the line written just before ours must be our parent. Warn loudly if
    not (the entry is already written; `attest_forks` documents it at the next drain)."""
    try:
        with config.AUDIT_CHAIN.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 4096 * tail))
            lines = [x for x in f.read().decode("utf-8", errors="replace").splitlines() if x.strip()]
        hashes = []
        for x in lines:
            with contextlib.suppress(json.JSONDecodeError, KeyError):
                hashes.append(json.loads(x)["entry_hash"])
        i = hashes.index(entry_hash)
        if i > 0 and hashes[i - 1] != prev:
            print(f"[audit] WARNING: FORK -- entry {entry_hash[:12]} claims parent {prev[:12]} but follows "
                  f"{hashes[i - 1][:12]} in {config.AUDIT_CHAIN}. Run `python -m pipeline.audit attest` "
                  f"when no job is appending.", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def relink_entries(entries: list[dict]) -> int:
    """Fold already-formed audit entries (read from per-shard chains written by a
    SLURM job array) onto the current canonical chain, in the order given.

    Only prev_hash + entry_hash are recomputed so the merged chain verifies
    linearly; every other field (timestamp, phase, action, actor, details,
    artifact_hashes) is PRESERVED from the original entry, so no provenance is
    lost. Called once, serially, by the Phase-5 merge step — never concurrently.
    Returns the number of entries folded. This is exactly the re-chain operation
    validated in the pre-ship corruption test (scenario F)."""
    config.AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    folded = 0
    for e in entries:
        with _chain_lock():
            prev = _last_hash() or config.GENESIS_PREV_HASH
            body = {
                "prev_hash": prev,
                "timestamp": e.get("timestamp"),
                "phase": e.get("phase"),
                "action": e.get("action"),
                "actor": e.get("actor"),
                "details": e.get("details", {}),
                "artifact_hashes": e.get("artifact_hashes", {}),
            }
            body["entry_hash"] = _sha256(prev + _canonical(body))
            with config.AUDIT_CHAIN.open("a", encoding="utf-8") as f:
                f.write(_canonical(body) + "\n")
        folded += 1
    return folded


def read_chain(path) -> list[dict]:
    """Parse a chain file (e.g. a per-shard log) into a list of entry dicts."""
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def verify_chain() -> tuple[bool, str]:
    """Recompute the chain end-to-end. Returns (ok, message)."""
    if not config.AUDIT_CHAIN.exists():
        return False, "no chain file"
    prev = config.GENESIS_PREV_HASH
    n = 0
    with config.AUDIT_CHAIN.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            claimed = entry.pop("entry_hash", None)
            if entry.get("prev_hash") != prev:
                return False, f"prev_hash break at line {i}"
            if _sha256(prev + _canonical(entry)) != claimed:
                return False, f"hash mismatch at line {i}"
            prev = claimed
            n += 1
    return True, f"{n} entries verified"


def diagnose_chain(path=None) -> dict:
    """Classify a chain file without modifying it.

    Returns {n, linkage_breaks: [1-indexed lines whose prev_hash != the previous
    entry's hash], self_hash_bad: [lines whose own hash does not match its content],
    repairable}. A chain is REPAIRABLE only if every entry's own hash is correct
    (self_hash_bad empty) -- i.e. the only defect is linkage (a fork from concurrent
    writers). Any self-hash mismatch means an entry's CONTENT changed, which is
    tampering/corruption and is never masked by a repair."""
    path = path or config.AUDIT_CHAIN
    entries = read_chain(path)
    breaks, bad = [], []
    prev_claimed = config.GENESIS_PREV_HASH
    for i, e in enumerate(entries, 1):
        body = {k: v for k, v in e.items() if k != "entry_hash"}
        if _sha256(str(e.get("prev_hash")) + _canonical(body)) != e.get("entry_hash"):
            bad.append(i)
        if e.get("prev_hash") != prev_claimed:
            breaks.append(i)
        prev_claimed = e.get("entry_hash")
    return {"n": len(entries), "linkage_breaks": breaks, "self_hash_bad": bad,
            "repairable": bool(breaks) and not bad}


def repair_chain(apply: bool = False) -> dict:
    """Re-link a chain whose only defect is a concurrent-writer FORK.

    Every field of every entry (timestamp, phase, action, actor, details,
    artifact_hashes) is preserved; only prev_hash/entry_hash are recomputed so the file
    is linear again. The original is kept verbatim as chain.log.pre-repair-<UTC>, and a
    `chain-repair` entry is appended recording the broken lines and the SHA-256 of the
    original so the repair itself is auditable. Refuses (raises) if any entry's own hash
    is wrong. Dry-run by default."""
    path = config.AUDIT_CHAIN
    d = diagnose_chain(path)
    if d["self_hash_bad"]:
        raise RuntimeError(f"refusing to repair: entries with wrong content hash at lines "
                           f"{d['self_hash_bad'][:10]} (tampering/corruption, not a fork)")
    if not d["linkage_breaks"]:
        return {"status": "no-op", **d}
    if not apply:
        return {"status": "dry-run (repairable)", **d}
    raw = path.read_bytes()
    orig_sha = hashlib.sha256(raw).hexdigest()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = path.with_name(f"{path.name}.pre-repair-{stamp}")
    with _chain_lock():
        backup.write_bytes(raw)
        entries = read_chain(path)
        tmp = path.with_name(path.name + ".repair-tmp")
        prev = config.GENESIS_PREV_HASH
        with tmp.open("w", encoding="utf-8") as f:
            for e in entries:
                body = {k: v for k, v in e.items() if k not in ("entry_hash", "prev_hash")}
                body["prev_hash"] = prev
                body["entry_hash"] = _sha256(prev + _canonical(dict(body)))
                f.write(_canonical(body) + "\n")
                prev = body["entry_hash"]
        os.replace(tmp, path)
    append("audit", "chain-repair", {
        "reason": "linkage fork from concurrent appenders (no locking before this fix)",
        "broken_lines": d["linkage_breaks"], "n_entries": d["n"],
        "original_file": backup.name, "original_sha256": orig_sha,
        "fields_preserved": ["timestamp", "phase", "action", "actor", "details", "artifact_hashes"],
        "recomputed": ["prev_hash", "entry_hash"]})
    ok, msg = verify_chain()
    return {"status": "repaired", "verified": ok, "message": msg, "backup": backup.name,
            "original_sha256": orig_sha, **d}


# ---------------------------------------------------------------- Option A: attest, never rewrite
def _scan_forks(entries: list[dict]) -> tuple[list[dict], list[int], list[int]]:
    """Return (forks, self_hash_bad lines, orphan lines). A fork is an entry whose parent is an
    EARLIER entry but not the line just before it. An orphan names a parent that does not
    occur earlier in the file (not a fork: deletion, reordering or splicing)."""
    seen: dict[str, int] = {}
    forks, bad, orphans = [], [], []
    prev_line_hash = config.GENESIS_PREV_HASH
    for i, e in enumerate(entries, 1):
        body = {k: v for k, v in e.items() if k != "entry_hash"}
        if _sha256(str(e.get("prev_hash")) + _canonical(body)) != e.get("entry_hash"):
            bad.append(i)
        p = e.get("prev_hash")
        if p != prev_line_hash:
            if p in seen:
                sib = next((j for j in range(i - 1, 0, -1) if entries[j - 1].get("prev_hash") == p), None)
                forks.append({"line": i, "entry_hash": e.get("entry_hash"), "timestamp": e.get("timestamp"),
                              "action": e.get("action"), "actor": e.get("actor"),
                              "parent_hash": p, "parent_line": seen[p],
                              "follows_line": i - 1, "follows_hash": prev_line_hash,
                              "sibling_line": sib,
                              "sibling_hash": entries[sib - 1].get("entry_hash") if sib else None})
            else:
                orphans.append(i)
        seen[e.get("entry_hash")] = i
        prev_line_hash = e.get("entry_hash")
    return forks, bad, orphans


def _attested(entries: list[dict]) -> set[str]:
    return {f["entry_hash"] for e in entries if e.get("action") == FORK_ACTION
            for f in e.get("details", {}).get("forks", [])}


def verify_chain_dag(path=None) -> tuple[bool, str]:
    """Verifier used once a chain carries attested forks (repair Option A, 2026-11-30).
    Passes iff every entry's own hash matches its content, every prev_hash names an entry
    EARLIER in the file (or genesis), and every entry that does not follow its parent is
    listed in a `chain-fork-attestation` entry that comes after it. Any edit, deletion or
    reordering still fails; only documented concurrent-writer forks are accepted."""
    path = path or config.AUDIT_CHAIN
    if not path.exists():
        return False, "no chain file"
    entries = read_chain(path)
    forks, bad, orphans = _scan_forks(entries)
    if bad:
        return False, f"content hash mismatch at lines {bad[:10]}"
    if orphans:
        return False, f"parent not found earlier in the chain at lines {orphans[:10]}"
    att_pos = {}
    for i, e in enumerate(entries, 1):
        if e.get("action") == FORK_ACTION:
            for f in e.get("details", {}).get("forks", []):
                att_pos.setdefault(f["entry_hash"], i)
    missing = [f["line"] for f in forks if att_pos.get(f["entry_hash"], 0) <= f["line"]]
    if missing:
        return False, f"unattested fork at lines {missing[:10]}"
    return True, f"{len(entries)} entries verified ({len(forks)} attested forks)"


def attest_forks(apply: bool = False) -> dict:
    """Repair Option A: document every not-yet-attested fork in one appended
    `chain-fork-attestation` entry; never rewrite an existing line. Refuses on any content-hash
    failure or orphan (those are not forks). Run only when no job is appending. Dry-run by default."""
    path = config.AUDIT_CHAIN
    raw = path.read_bytes()
    entries = read_chain(path)
    forks, bad, orphans = _scan_forks(entries)
    if bad:
        raise RuntimeError(f"refusing: content hash mismatch at lines {bad[:10]} (tampering/corruption, not a fork)")
    if orphans:
        raise RuntimeError(f"refusing: parent missing at lines {orphans[:10]} (not a concurrent-writer fork)")
    done = _attested(entries)
    new = [f for f in forks if f["entry_hash"] not in done]
    out = {"n_entries": len(entries), "forks_total": len(forks), "already_attested": len(forks) - len(new),
           "new": [f["line"] for f in new], "chain_sha256": hashlib.sha256(raw).hexdigest()}
    if not new:
        return {"status": "no-op", **out}
    if not apply:
        return {"status": "dry-run", **out, "forks": new}
    h = append("audit", FORK_ACTION, {
        "forks": new, "n_entries_scanned": len(entries), "chain_sha256_scanned": out["chain_sha256"],
        "cause": "concurrent appenders; 30 s stale-lock breaking in audit._chain_lock (fixed 2026-11-30)",
        "content_hashes": "every entry's own hash verified; no line rewritten",
        "policy": "Option A (docs/Audit_Chain_Repair_Plan.md): attest, never rewrite; verify with verify_chain_dag"})
    ok, msg = verify_chain_dag()
    return {"status": "attested", "entry": h, "verified_dag": ok, "message": msg, **out}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if cmd == "verify":
        print(verify_chain())
    elif cmd == "verify-dag":
        print(verify_chain_dag())
    elif cmd == "diagnose":
        print(json.dumps(diagnose_chain(), indent=2))
    elif cmd == "attest":
        print(json.dumps(attest_forks(apply="--apply" in sys.argv), indent=2))
    elif cmd == "repair":
        print(json.dumps(repair_chain(apply="--apply" in sys.argv), indent=2))
    else:
        raise SystemExit("usage: python -m pipeline.audit [verify|verify-dag|diagnose|attest [--apply]|repair [--apply]]")
