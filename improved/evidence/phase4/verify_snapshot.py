"""Verify the published Phase 4 aggregate export using only Python's standard library."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIR = HERE / "windows"
ARMS = [f"{m}M{i}" for m in ("Logit", "XGB") for i in range(10)] + ["MACD"]
METRICS = "cumulative_pct cagr_pct mdd_pct buys sharpe exposure dsr pbo".split()
STATS = "mean_bp lo_bp hi_bp p holm".split()
COSTS = ("low", "base", "high")
MODES = ("fixed", "shoulder")
BLOCKS = ("10", "20", "60")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source(name, digest):
    text = (DIR / name).read_text(encoding="utf8")
    require(
        hashlib.sha256(text.encode()).hexdigest() == digest, "Snapshot changed: " + name
    )
    return text


def numbers(row, fields):
    values = [row[k] for k in fields]
    require(
        all(type(x) in (int, float) and math.isfinite(x) for x in values),
        "Expected numeric fields",
    )
    return values


def check(report, data):
    require(set(data) == set(MODES), "Unexpected modes")
    summary, tests, folds = [], [], []
    for mode in MODES:
        record = data[mode]
        require(set(record) == set(COSTS) | {"folds"}, mode)
        require(
            set(record["folds"]) == {str(y) for y in range(2020, 2026)},
            "Unexpected folds",
        )
        for year, values in record["folds"].items():
            train, test, k, end, choice = values
            require(
                all(type(v) is int for v in (train, test, k, end))
                and train > 0
                and test > 0
                and k in (0, 1)
                and end < int(year) * 10000
                and re.fullmatch("M[0-8]", choice),
                "Fold fields",
            )
            folds.append([mode, year, *values])
        require(sum(v[1] for v in record["folds"].values()) == 13403, "Candidate count")
        section = report.split("## " + mode + " · 후보 13,403건")[1].split("## ")[0]
        lines = section.splitlines()
        require(
            len([s for s in lines if s.startswith("|")]) == 23, "Wrong report length"
        )
        for cost in COSTS:
            group = record[cost]
            require(set(group) == set(ARMS), "Unexpected arm")
            for arm in ARMS:
                row = group[arm]
                compared = arm not in ("MACD", "LogitM0", "XGBM0")
                require(
                    set(row) == set(METRICS) | ({"vs_M0"} if compared else set()),
                    "Unknown fields",
                )
                values = numbers(row, METRICS)
                require(
                    all(0 <= row[k] <= 1 for k in ("dsr", "pbo", "exposure"))
                    and row["pbo"] == group["MACD"]["pbo"],
                    "Invalid diagnostic",
                )
                require(type(row["buys"]) is int and row["buys"] >= 0, "Buys")
                summary.append([mode, cost, arm, *values])
                if cost == "base":
                    row_text = (
                        "|"
                        + arm
                        + "|"
                        + "".join(f"{x:.2f}%|" for x in values[:3])
                        + str(row["buys"])
                        + "|"
                    )
                    require(row_text in lines, mode + " " + arm + " report mismatch")
                if not compared:
                    continue
                require(set(row["vs_M0"]) == set(BLOCKS), "Missing block")
                for block, t in row["vs_M0"].items():
                    require(set(t) == set(STATS), "Invalid contrast")
                    mean, lo, hi, p, holm = numbers(t, STATS)
                    require(lo <= hi and 0 <= p <= holm <= 1, "Invalid interval or p")
                    tests.append(
                        [mode, cost, arm, arm[:-2] + "M0", block, mean, lo, hi, p, holm]
                    )
                    if cost == "base" and block == "20" and arm.endswith("M9"):
                        line = f"- {arm}-M0 {mean:.2f}bp (95% 구간 {lo:.2f}~{hi:.2f}bp, Holm p={holm:.3f})"
                        require(line in lines, "M9 comparison mismatch")
    return {
        "summary": (["mode", "cost", "arm", *METRICS[:-1], "pbo_family"], summary),
        "contrasts": (["mode", "cost", "arm", "reference", "block", *STATS], tests),
        "folds": (
            "mode year train_n test_n xgb_m0_choice train_end xgb_m9_arm".split(),
            folds,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Regenerate the three aggregate CSVs only"
    )
    args = parser.parse_args()
    report = source(
        "REPORT.md", "f1bbfe0db8bb33ebb40d6b611cdf85271936dc3a3257a48cb4c0000c8a4da552"
    )
    raw = source(
        "OT_SCS_Phase4_Check.json",
        "ebd492a2cc1df3621e5f01d867b8a21f8d41b7b95832aeec1477bcc3388db82d",
    )
    export = json.loads(raw)
    require(set(export) == {"units", "results"}, "Unexpected export")
    tables = check(report, export["results"])
    for name, (fields, rows) in tables.items():
        path = DIR / (name + ".csv")
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)
        if args.write:
            path.write_text(stream.getvalue(), encoding="utf8", newline="")
        require(
            path.read_text(encoding="utf8") == stream.getvalue(),
            "CSV mismatch: " + name,
        )
        print(name, len(rows))
    html = (HERE / "OT_SCS_Phase4_Review.html").read_text(encoding="utf8")
    embedded = html.split('id="snapshot">', 1)[1].split("</script>", 1)[0]
    require(json.loads(embedded) == export, "HTML diagnostic data mismatch")
    tests = tables["contrasts"][1]
    print(
        "42 report rows and 4 M9 comparisons match. Significant vs M0 after Holm:",
        sum(r[-1] < 0.05 for r in tests),
    )


if __name__ == "__main__":
    main()
