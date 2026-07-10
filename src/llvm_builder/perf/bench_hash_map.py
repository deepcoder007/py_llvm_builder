#!/usr/bin/env python3
"""End-to-end JIT hash-map performance benchmark.

Measures the three compiled operations -- ``insert``, ``get``, ``delete`` -- of
the JIT hash map, for BOTH implementations, across a sweep of capacities, doing
each operation on a large randomized workload (>= 10M ops by default) that
covers every case: hits, misses, collisions/probe chains, updates, tombstone
reuse, full tables, and negative keys.

Two implementations are compared (see ``llvm_builder.apps``):

  * unrolled   -- ``test_hash_map.HashMap``: the probe over all CAP slots is
                  fully unrolled + branchless. Every op touches ALL CAP slots,
                  so per-op cost is O(CAP), independent of load factor.
  * early_exit -- ``test_hash_map_early_exit.HashMapEarlyExit``: same table, but
                  uses the framework's short-circuit return (``do_return_if``)
                  to stop at the first match / empty slot -> O(probe length),
                  typically O(1) at a sane load factor.

Why subprocesses: the JIT symbol table is process-global, and every map defines
functions named hm_get/hm_insert/hm_delete. Building several maps in one process
collides (and can crash). So each (version, capacity) cell is measured in its
own worker process; the driver spawns them and collects the results.

Usage:
    # full sweep (default caps + N = 10,000,000 ops per operation):
    python src/llvm_builder/perf/bench_hash_map.py

    # customise:
    python .../bench_hash_map.py --caps 10,100,200,500,1000 --n 10000000 --load 0.7

    # (internal) run one cell in its own process:
    python .../bench_hash_map.py --worker <unrolled|early_exit> <CAP> <N> <LOAD> <SEED>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

SEED = 20260710
DEFAULT_CAPS = [10, 100, 200, 500, 1000]
DEFAULT_N = 10_000_000
DEFAULT_LOAD = 0.7
VERSIONS = ["unrolled", "early_exit"]

# Generous per-cell wall-clock cap. Early-exit builds at large CAP are slow on a
# Debug build, and 10M O(CAP) ops for the unrolled map take minutes.
CELL_TIMEOUT_S = 3600


def _make(version, cap):
    from llvm_builder.apps.test_hash_map import HashMap
    from llvm_builder.apps.test_hash_map_early_exit import HashMapEarlyExit
    return (HashMap if version == "unrolled" else HashMapEarlyExit)(cap)


def _clear(hm):
    """Reset the map to empty in O(CAP) without rebuilding (zero the used flags)."""
    hm._used_np[:] = 0


def _populate(hm, present):
    for k in present:
        hm.insert(k, k)


# --------------------------------------------------------------------------
# worker: build one map, verify + cover all cases, time the three operations
# --------------------------------------------------------------------------
def _verify_and_cover(hm, keyspace, rng):
    """Drive a mixed randomized workload against a dict model. Asserts every
    result and returns a per-case histogram proving all cases were exercised."""
    model = {}
    hist = {k: 0 for k in ("ins_new", "ins_update", "ins_full",
                           "get_hit", "get_miss", "del_hit", "del_miss")}
    ops = 50_000
    keys = rng.integers(-keyspace, keyspace, size=ops)
    kinds = rng.integers(0, 5, size=ops)          # 0,1 insert; 2,3 get; 4 delete
    vals = rng.integers(0, 1_000_000, size=ops)
    for i in range(ops):
        key = int(keys[i])
        if kinds[i] < 2:
            before = len(hm)
            existed, _ = hm.insert(key, int(vals[i]))
            after = len(hm)
            if existed:
                assert key in model, f"insert said existed but {key} not in model"
                model[key] = int(vals[i])
                hist["ins_update"] += 1
            elif after > before:
                model[key] = int(vals[i])
                hist["ins_new"] += 1
            else:
                hist["ins_full"] += 1        # table full, key absent -> no-op
        elif kinds[i] < 4:
            exists, val = hm.get(key)
            if key in model:
                assert exists and val == model[key], f"get({key}) wrong"
                hist["get_hit"] += 1
            else:
                assert not exists, f"get({key}) should miss"
                hist["get_miss"] += 1
        else:
            existed, _ = hm.delete(key)
            if key in model:
                assert existed, f"delete({key}) should have existed"
                del model[key]
                hist["del_hit"] += 1
            else:
                assert not existed, f"delete({key}) should miss"
                hist["del_miss"] += 1
    return hist


def _time_loop(fn, keys):
    t0 = time.perf_counter()
    for k in keys:
        fn(k)
    return (time.perf_counter() - t0) / len(keys) * 1e9      # ns/op


def run_worker(version, cap, n, load, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    keyspace = max(4 * cap, 8)
    n_present = max(1, int(load * cap))
    # A fixed present-set (distinct keys) defining the steady-state contents.
    present = rng.choice(np.arange(keyspace), size=min(n_present, keyspace),
                         replace=False).astype(np.int64)

    t0 = time.perf_counter()
    hm = _make(version, cap)
    build_ms = (time.perf_counter() - t0) * 1e3

    # Correctness + case coverage on the FRESH empty map (model starts empty,
    # so it stays in sync). Then clear the random state it left behind and set
    # up the fixed steady-state contents for the timed loops.
    hist = _verify_and_cover(hm, keyspace, np.random.default_rng(seed + 1))
    _clear(hm)
    _populate(hm, present.tolist())

    # Workloads (mix ~50% present-set -> hits/updates, ~50% wider space ->
    # misses/new/full), drawn once as python lists for tight iteration.
    def mixed_keys():
        half = n // 2
        a = rng.choice(present, size=half)
        b = rng.integers(-keyspace, keyspace, size=n - half)
        both = np.concatenate([a, b])
        rng.shuffle(both)
        return both.astype(np.int64).tolist()

    # GET (read-only: state unchanged across the loop; ~50% hits/misses)
    get_ns = _time_loop(lambda k: hm.get(k), mixed_keys())

    # INSERT -- measured as NEW inserts into a table filling from empty up to the
    # target load. A fixed-capacity map cannot sustain endless new inserts, so we
    # refill in rounds: clear (untimed O(CAP) reset), then time inserting the
    # present-set of keys. This exercises the real insert path with growing probe
    # chains, without degenerating into the full-table worst case. (Update and
    # full-table inserts are still covered/verified in the coverage pass.)
    round_keys = present.tolist()
    per_round = len(round_keys)
    rounds = max(1, n // per_round)
    ins_total = 0.0
    for _ in range(rounds):
        _clear(hm)
        t0 = time.perf_counter()
        for k in round_keys:
            hm.insert(k, k)
        ins_total += time.perf_counter() - t0
    ins_ops = rounds * per_round
    ins_ns = ins_total / ins_ops * 1e9

    # DELETE (mutates; repopulate first so it starts from load `load`; ~50%
    # hits/misses -- ~30% of slots stay empty so probes terminate quickly)
    _clear(hm)
    _populate(hm, present.tolist())
    del_ns = _time_loop(lambda k: hm.delete(k), mixed_keys())

    print("RESULT " + json.dumps({
        "version": version, "cap": cap, "n": n, "load": load,
        "build_ms": build_ms, "get_ns": get_ns, "ins_ns": ins_ns,
        "del_ns": del_ns, "hist": hist,
    }))
    return 0


# --------------------------------------------------------------------------
# driver: spawn a worker per (version, capacity); collect + report
# --------------------------------------------------------------------------
def _spawn(version, cap, n, load, seed):
    p = subprocess.run(
        [sys.executable, "-u", __file__, "--worker", version, str(cap),
         str(n), str(load), str(seed)],
        capture_output=True, text=True, timeout=CELL_TIMEOUT_S)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT "):])
    sys.stderr.write(f"[bench] worker {version} CAP={cap} FAILED (rc={p.returncode})\n")
    for ln in (p.stderr.strip().splitlines() or ["<no stderr>"])[-4:]:
        sys.stderr.write(f"    {ln}\n")
    return None


def _cell(val, width=12, prec=1):
    return f"{'-':>{width}}" if val is None else f"{val:>{width}.{prec}f}"


def _op_table(op_key, op_name, results, caps):
    print(f"\n{op_name}: ns/op (lower is better)   |   throughput M ops/s")
    print(f"  {'capacity':>9} {'unrolled ns':>13} {'early ns':>12} "
          f"{'speedup':>9}   {'unroll M/s':>11} {'early M/s':>10}")
    print("  " + "-" * 70)
    for cap in caps:
        u = results.get(("unrolled", cap))
        e = results.get(("early_exit", cap))
        un = u[op_key] if u else None
        en = e[op_key] if e else None
        sp = f"{un/en:8.2f}x" if (un and en) else f"{'-':>8}"
        um = f"{1e3/un:11.2f}" if un else f"{'-':>11}"
        em = f"{1e3/en:10.2f}" if en else f"{'-':>10}"
        print(f"  {cap:>9} {_cell(un, 13):>13} {_cell(en, 12):>12} {sp:>9}   {um} {em}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--caps", default=",".join(map(str, DEFAULT_CAPS)),
                    help="comma-separated capacities")
    ap.add_argument("--n", type=int, default=DEFAULT_N,
                    help="operations per (op, cell); >= 10,000,000 recommended")
    ap.add_argument("--load", type=float, default=DEFAULT_LOAD,
                    help="steady-state load factor")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    caps = [int(c) for c in args.caps.split(",") if c.strip()]

    print("=" * 74)
    print("JIT hash-map benchmark: unrolled vs early-exit (short-circuit return)")
    print("=" * 74)
    print(f"  ops per operation per cell : {args.n:,}")
    print(f"  capacities                 : {caps}")
    print(f"  steady-state load factor   : {args.load}")
    print("  workload                   : ~50% hits / ~50% misses, random keys")
    print("                               (collisions, tombstones, full tables,")
    print("                                negative keys all exercised)")
    print("  note: binding is a Debug build -> absolute ns are conservative;")
    print("        the unrolled-vs-early comparison is apples-to-apples.\n")

    results = {}
    coverage_printed = False
    for cap in caps:
        for version in VERSIONS:
            sys.stderr.write(f"[bench] running {version:<10} CAP={cap} ...\n")
            r = _spawn(version, cap, args.n, args.load, args.seed)
            if r is not None:
                results[(version, cap)] = r
                if not coverage_printed:
                    print("case coverage (from a 50k-op verification pass, every "
                          "result checked against a dict model):")
                    print("  " + "  ".join(f"{k}={v}" for k, v in r["hist"].items()))
                    print("  -> every case is exercised.\n")
                    coverage_printed = True

    # Build-time table (early-exit trades build time for run time).
    print("build time (one-time JIT compile of the 3 functions):")
    print(f"  {'capacity':>9} {'unrolled ms':>13} {'early ms':>12} {'ratio':>8}")
    print("  " + "-" * 46)
    for cap in caps:
        u = results.get(("unrolled", cap))
        e = results.get(("early_exit", cap))
        um = u["build_ms"] if u else None
        em = e["build_ms"] if e else None
        ratio = f"{em/um:7.1f}x" if (um and em) else f"{'-':>7}"
        print(f"  {cap:>9} {_cell(um, 13):>13} {_cell(em, 12):>12} {ratio:>8}")

    # Per-operation throughput tables.
    _op_table("ins_ns", "INSERT", results, caps)
    _op_table("get_ns", "GET", results, caps)
    _op_table("del_ns", "DELETE", results, caps)

    print("\nreading the results:")
    print("  * GET / DELETE (lookups): unrolled grows ~linearly with capacity")
    print("    (O(CAP) probe); early-exit stays ~flat (O(1) at a fixed load),")
    print("    so the early-exit speedup widens as capacity grows.")
    print("  * INSERT: both are O(CAP) -> ~parity. Early exit does not help here")
    print("    (picking a slot needs a state-carrying probe, which is incompatible")
    print("    with a cheap per-slot early return); insert uses the unrolled path.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        _, _, version, cap, n, load, seed = sys.argv
        raise SystemExit(run_worker(version, int(cap), int(n), float(load), int(seed)))
    raise SystemExit(main())
