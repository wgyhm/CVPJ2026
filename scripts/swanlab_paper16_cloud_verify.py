"""Read cloud series back and compare a fixed source-journal snapshot point by point."""

import argparse
from collections import defaultdict
import json
import math
import os
import sys

from swanlab_paper16_cloud import IDS, LOGS, PROJECT, ROOT, CAMPAIGN, SYNC, configure, credentials, events, now, numeric_event, run_id, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", default="backfill")
    parser.add_argument("--experiments", nargs="+", choices=IDS, default=list(IDS))
    args = parser.parse_args()
    selected=set(args.experiments)
    os.environ["SWANLAB_API_KEY"] = sys.stdin.read().strip()
    configure()
    import swanlab

    api = swanlab.Api(api_key=credentials())
    target_path = SYNC / f"verification-targets-{args.round}.json"
    if not target_path.exists():
        counts={}
        for identifier in args.experiments:
            records=events(LOGS/f'{identifier}.jsonl')
            costs=events(ROOT/'models/yolo26/runs'/f'{CAMPAIGN}-{identifier}'/'costs.jsonl')
            cost_epochs={c['epoch'] for c in costs}
            count=0
            for event in records:
                if event['event']=='epoch' and event['epoch'] not in cost_epochs:break
                count+=1
            if not count:raise RuntimeError(f'No source events: {identifier}')
            counts[identifier]=count
        write_json(target_path,counts)
    targets = json.loads(target_path.read_text())
    previous = None
    if args.round in {"incremental", "incremental2"}:
        previous_round = "backfill" if args.round == "incremental" else "incremental"
        previous = json.loads((SYNC / f"cloud-verification-{previous_round}.json").read_text())
        if not previous["passed"]:
            raise RuntimeError("Previous verification round must pass first")
    result = {"checked": now(), "project": PROJECT, "round": args.round, "experiments": {}}
    for identifier, count in targets.items():
        records = events(LOGS / f"{identifier}.jsonl")[:count]
        expected = defaultdict(dict)
        costs = {c["epoch"]: c for c in events(ROOT / "models/yolo26/runs" / f"{CAMPAIGN}-{identifier}" / "costs.jsonl")}
        for index, event in enumerate(records, 1):
            values = numeric_event(event, index)
            for key, value in values.items():
                expected[key][index] = value
        run = api.run(f"{PROJECT}/{run_id(identifier)}")
        raw = run.metrics(keys=list(expected), all=True)
        observed = {series["key"]: {int(p["step"]): float(p["value"]) for p in series.get("metrics", [])
                                  if "step" in p and "value" in p}
                    for series in raw["list"]}
        # The export can lag newly backfilled older points. A sampled response
        # can only add explicitly returned exact step/value pairs; it never
        # substitutes interpolation for a missing source record.
        incomplete_keys = [key for key, values in expected.items()
                           if any(index not in observed.get(key, {}) for index in values)]
        if incomplete_keys:
            live = run.metrics(keys=incomplete_keys, sample=1500, x_axis="step")
            for series in live["list"]:
                points = observed.setdefault(series["key"], {})
                for point in series.get("metrics", []):
                    index, value = point.get("index"), point.get("data")
                    if isinstance(index, (int, float)) and isinstance(value, (int, float)):
                        points.setdefault(int(index), float(value))
        missing, wrong, verified, redundant_progress = [], [], 0, 0
        for key, values in expected.items():
            for index, value in values.items():
                actual = observed.get(key, {}).get(index)
                if actual is None:
                    missing.append((key, index))
                elif not math.isclose(actual, value, rel_tol=1e-6, abs_tol=1e-7):
                    wrong.append((key, index, value, actual))
                else:
                    verified += 1
        item = {"id": run_id(identifier), "url": run.url, "cloud_state": run.state,
                "target_events": count, "target_source_batch": records[-1]["batch"],
                "target_source_epoch": records[-1]["epoch"], "verified_points": verified,
                "missing_points": len(missing), "wrong_values": len(wrong),
                "identical_progress_pairs_already_present": redundant_progress,
                "missing_examples": missing[:3], "wrong_examples": wrong[:3],
                "passed": not missing and not wrong}
        cloud_logs = run.logs()
        item["cloud_console_count"] = cloud_logs.get("count", 0)
        item["passed"] = item["passed"] and item["cloud_console_count"] > 0
        if previous is not None:
            earlier = previous["experiments"][identifier]
            item["new_source_events"] = count - earlier["target_events"]
            item["new_source_batches"] = item["target_source_batch"] - earlier["target_source_batch"]
            item["new_metric_points"] = verified - earlier["verified_points"]
            item["new_console_lines"] = item["cloud_console_count"] - earlier["cloud_console_count"]
            item["passed"] = item["passed"] and all(item[k] > 0 for k in (
                "new_source_events", "new_source_batches", "new_metric_points", "new_console_lines"))
        result["experiments"][identifier] = item
        print(json.dumps({identifier: item}), flush=True)
    result["passed"] = set(result["experiments"]) == selected and all(i["passed"] for i in result["experiments"].values())
    write_json(SYNC / f"cloud-verification-{args.round}.json", result)
    write_json(SYNC / "cloud-verification.json", result)
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        secret = os.environ.get("SWANLAB_API_KEY", "")
        message = str(error).replace(secret, "[REDACTED]") if secret else str(error)
        print(f"{type(error).__name__}: {message}", file=sys.stderr, flush=True)
        raise SystemExit(1)
