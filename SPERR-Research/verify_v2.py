"""Independent, standard-library-only audit of saved V2 measurements.

Run from SPERR-Research with Python 3.11+. Does not load DLLs or raw fields.
This checks the evidence and the published reductions, not the codec itself.
"""
import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path("results/v2")
TESTS = {"cross": "manifest", "replay": "external", "new": "holdout-v2"}
TARGETS = {"A": (55., 65., 70., 75., 85.), "B": (.25, .5, .75, 1., 2.)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, where):
    if not condition:
        raise ValueError(str(where))


def close(x, y):
    return math.isclose(x, float(y), rel_tol=1e-11, abs_tol=1e-12)


def screen(fields):
    """Repeat the ranking from raw patch trials, including failed probes."""
    folder = ROOT / "screen"
    rank = read(folder / "ranking.json")
    trials = {r["field"]: read(folder / (r["field"] + ".json")) for r in fields}
    scores = defaultdict(dict)
    families = sorted({r["family"] for r in fields})
    check(len(families) == 4 and len(rank["pool"]) == 20, "screen dimensions")
    for key in rank["pool"]:
        for family in families:
            by_field = []
            for r in fields:
                if r["family"] != family:
                    continue
                t = trials[r["field"]]
                gains = []
                for target, base, candidate in zip((55, 70, 85), t["D0"], t[key], strict=True):
                    for z in (base, candidate):
                        check(1 <= len(z["probes"]) <= 12, key)
                        if z["ok"]:
                            check(target <= z["psnr"] <= target + .1 and z["bytes"] > 0, key)
                    if base["ok"]:
                        gains.append(math.log(base["bytes"] / candidate["bytes"]) if candidate["ok"] else -.25)
                if gains:
                    by_field.append(st.mean(gains))
            scores[key][family] = st.mean(by_field)
            check(close(scores[key][family], rank["gains"][key][family]), (key, family))
    for omit in families + ["final"]:
        choice = rank["selected"][omit]
        totals = {}
        for k, per_family in scores.items():
            vals = [v for f, v in per_family.items() if f != omit]
            totals[k] = (min(vals) + st.mean(vals)) / 2
            check(close(totals[k], choice["scores"][k]), (k, omit))
        winner = max(totals, key=totals.get)
        check((choice["id"], choice["config"]) == (winner, rank["pool"][winner]), omit)
    return rank["selected"]


def audit_point(path, track, target, row, batch, threads):
    rec = read(path)
    check((rec["target"], rec["track"], rec["row"], rec["batch"], rec["threads"]) ==
          (target, track, row, batch, threads), path)
    cap = math.floor(math.prod(int(row[d]) for d in "xyz") * target / 8)
    versions = [rec[k] for k in ("stock", "v1", "v2")]
    for z in versions:
        if track == "A":
            check(1 <= len(z["probes"]) <= (11 if z is versions[-1] else 12), path)
        if z["ok"]:
            check(z["bytes"] > 0 and close(-20 * math.log10(z["nrmse"]), z["psnr"]), path)
            check(target <= z["psnr"] <= target + .1 if track == "A" else
                  .999 * cap <= z["bytes"] <= cap, path)
    v = versions[-1]
    if v["ok"]:
        check(len(bytes.fromhex(rec["stream_sha256"])) == 32, path)
        if track == "B":
            check(sum(v["allocated"]) + v["header"] == v["bytes"], path)
            check(v["psnr"] == max(v["alternatives"].values()) == v["alternatives"][v["method"]], path)
            check(all(v["rmse"] <= z["rmse"] for z in versions if z["ok"]), path)
    if not all(z["ok"] for z in versions):
        print("Unpaired", path)
        return None
    base, prior, current = versions
    if track == "A":
        return (prior["bytes"] / base["bytes"], current["bytes"] / base["bytes"],
                current["bytes"] / prior["bytes"])
    return (prior["psnr"] - base["psnr"], current["psnr"] - base["psnr"],
            current["psnr"] - prior["psnr"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="allow missing measurements")
    args = parser.parse_args()
    cases = [[b, r] for b, name in TESTS.items() for r in rows(f"datasets/{name}.csv")]
    check(len(cases) == 18, "case count")
    selected = screen([r for b, r in cases if b == "cross"])
    parents = read(Path("results/screen/frozen.json"))
    defaults = read(Path("datasets/v2-defaults.json"))
    summary = {(r["batch"], r["track"]): r for r in rows("reports/v2-summary.csv") if r["level"] == "all"}
    points = rows("reports/v2-points.csv")
    index = {(r["batch"], r["family"], r["field"], r["track"], float(r["target"])): r for r in points}
    check(len(index) == len(points), "duplicate points")
    checked = matched = 0
    for track, targets in TARGETS.items():
        lock = read(ROOT / f"freeze-{track}.json")
        check(lock["cases"] == cases and lock["assignments"]["final"] == defaults[track], track)
        for batch in TESTS:
            data = defaultdict(lambda: defaultdict(list))
            for b, r in cases:
                if b != batch:
                    continue
                family, field = r["family"], r["field"]
                key = family if b == "cross" else "final"
                cfg = lock["assignments"][key]
                check(cfg["parent"] == parents[key][track]["config"], key)
                if track == "A":
                    check(cfg["group"] == selected[key]["config"] and cfg["id"] == selected[key]["id"], key)
                for target in targets:
                    path = ROOT / b / family / field / track / f"{target}.json"
                    point = index.get((b, family, field, track, target))
                    # A running campaign may have atomically added later records.
                    if args.partial and point is None:
                        continue
                    check(point is not None, path)
                    values = audit_point(path, track, target, r, b, lock["threads"])
                    check(point["paired"] == str(values is not None), path)
                    checked += 1
                    if values is not None:
                        check(close(1 - values[2] if track == "A" else values[2], point["gain"]), path)
                        matched += 1
                        data[family][field].append(values)
            if not data:
                continue
            stat = summary[batch, track]
            n = sum(len(v) for fields in data.values() for v in fields.values())
            check(n == int(stat["matched"]), (batch, track, n))
            avg = st.geometric_mean if track == "A" else st.mean
            for i, name in enumerate(("vs_stock_v1", "vs_stock_v2", "vs_v1")):
                value = avg(avg(avg(v[i] for v in pts) for pts in fam.values()) for fam in data.values())
                gain = 1 - value if track == "A" else value
                check(close(gain, stat[name]), (batch, track, name, gain))
            print(track, batch, n, f"{gain:+.3%}" if track == "A" else f"{gain:+.5f} dB")
    check(checked == len(points), "unexpected points")
    print(f"Verified 20 configurations and {checked}/180 records, {matched} paired")


if __name__ == "__main__":
    main()
