"""CPU cloud backfill and incremental relay for the final 16 architecture experiments.

Only reads training artifacts. Credentials enter through stdin/environment and
are never persisted. GPU process liveness comes from the shared queue, not CPU PIDs.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = "paper16-640-soft-20261213"
IDS = ('E1216', 'E1201', 'E1202', 'E1203', 'E1200', 'E1215', 'E1210', 'E1211', 'E1204', 'E1205', 'E1206', 'E1207', 'E1208', 'E1209', 'E1212', 'E1213')
DIRECTORY = ROOT / "experiments" / CAMPAIGN
SYNC = DIRECTORY / "swanlab-cloud"
LOGS = ROOT / "models/yolo26/logs" / CAMPAIGN
PROJECT = "wgyhm/CVPJ"


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def events(path):
    """Do not consume a record until its terminating newline is visible."""
    if not path.exists():
        return []
    content = path.read_bytes()
    return [json.loads(line) for line in content[:content.rfind(b"\n") + 1].splitlines()]


def run_id(identifier):
    checksum = json.loads((DIRECTORY / "cpu-approved.json").read_text())["config_sha256"]
    return "p2" + hashlib.sha256(f"{CAMPAIGN}:{checksum}:{identifier}".encode()).hexdigest()[:22]


def numeric_event(event, index):
    if event['event'] != 'epoch':
        return {}
    metrics=event['metrics']
    columns={
        'train/box_loss':'train/box_loss', 'train/cls_loss':'train/cls_loss',
        'train/dfl_loss':'train/dfl_loss', 'train/lr':'lr/pg1',
        'val/box_loss':'val/box_loss', 'val/cls_loss':'val/cls_loss',
        'val/dfl_loss':'val/dfl_loss', 'val/mAP':'competition/mAP_0_14_IoU_gt_0.4',
        'val/raw_mAP15':'competition/raw_mAP15','val/p2_top300':'competition/p2_top300',
        'val/mAP_abnormal14':'competition/mAP_0_13_IoU_gt_0.4',
        'val/normal_false_positive_rate':'competition/normal_image_false_positive_rate',
    }
    values={key:float(metrics[source]) for key,source in columns.items()}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError('Non-finite selected SwanLab metric')
    values['epoch/index']=event['epoch']
    return values


def configure():
    for key, path in {
        "SWANLAB_ROOT": ROOT / ".config/swanlab",
        "SWANLAB_LOG_DIR": LOGS / "swanlab-cloud-sdk",
        "XDG_CACHE_HOME": ROOT / ".cache", "TMPDIR": ROOT / ".cache/tmp",
    }.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ["NETRC"] = str(ROOT / ".config/swanlab/.netrc")
    os.environ["NO_PROXY"] = ",".join(filter(None, [os.getenv("NO_PROXY"), "swanlab.cn", ".swanlab.cn"]))
    os.environ["no_proxy"] = os.environ["NO_PROXY"]


def credentials():
    key = os.environ.get("SWANLAB_API_KEY", "").strip()
    if not key or "\n" in key:
        raise ValueError("A single SwanLab API key is required in the CPU process environment")
    return key


def worker(identifier):
    configure()
    import swanlab

    key = credentials()
    swanlab.login(api_key=key, save=False)
    run_dir = ROOT / "models/yolo26/runs" / f"{CAMPAIGN}-{identifier}"
    resolved = json.loads((run_dir / "resolved.json").read_text())
    journal = LOGS / f"{identifier}.jsonl"
    initial = events(journal)
    if not initial or initial[0]["event"] != "start":
        raise RuntimeError("Missing training start event")
    metadata = {**resolved["args"], **initial[0]["config"], "experiment_id": identifier,
                "campaign": CAMPAIGN, "initialization": resolved["initialization"], "pretrained": resolved["pretrained"],
                "input_normalization": resolved["input_normalization"], "train_labels": resolved["train_labels"],
                "architecture_sha256": resolved["architecture_sha256"],
                "initial_state_sha256": resolved["initial_state_sha256"],
                "source_started_utc": resolved["started_utc"], "gpu_uuid": resolved["gpu_uuid"],
                "source_config_sha256": resolved["config_sha256"], "flat_cosine_schedule": resolved["schedule"],
                "metric_step": "journal ordinal; visible train/val charts use epoch/index", "metric_protocol": "val/mAP: Gaussian Soft-NMS sigma=0.5 VOC2010 all-points, strict IoU>0.4, 15 classes; abnormal14 excludes No finding"}
    settings = swanlab.Settings(terminal={"proxy_type": "stdout"}, probe={
        "hardware": False, "runtime": False, "requirements": False, "conda": False,
        "git": False, "swanlab": False, "monitor": False, "monitor_disk_dir": str(ROOT),
    })
    experiment_id = run_id(identifier)
    run = swanlab.init(workspace="wgyhm", project="CVPJ", id=experiment_id, resume="allow",
                       name=f"Paper16 train6858 {resolved['module_kind']} · {identifier} · {resolved['model']} · {resolved['args']['imgsz']} · e1-160",
                       group=CAMPAIGN, config=metadata, mode="online", on_online_error="raise",
                       log_dir=str(LOGS / "swanlab-cloud-sdk" / identifier), settings=settings)
    if run.mode not in {"online", "cloud"}:
        raise RuntimeError("SwanLab did not enter online mode")
    swanlab.define_metric('train/*', x_axis='epoch/index')
    swanlab.define_metric('val/*', x_axis='epoch/index')
    swanlab.define_metric('epoch/index', hidden=True)
    processed, console_bytes, last_batch = 0, 0, 0
    ansi = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

    def status(state):
        write_json(SYNC / f"{identifier}.json", {
            "state": state, "id": experiment_id, "url": run.url, "project_url": run.url.split("/runs/")[0],
            "experiment": identifier, "pid": os.getpid(), "events_enqueued": processed,
            "last_source_batch": last_batch, "console_bytes_enqueued": console_bytes,
            "updated": now(), "cloud_acknowledgement": "See cloud-verification.json; enqueued events are not cloud verification",
        })

    def forward_console(final=False):
        nonlocal console_bytes
        with (LOGS / f"{identifier}.console.log").open("rb") as stream:
            stream.seek(console_bytes)
            chunk = stream.read(2 * 1024 * 1024)
        end = len(chunk) if final else max(chunk.rfind(b"\n"), chunk.rfind(b"\r")) + 1
        for line in ansi.sub("", chunk[:end].decode(errors="replace")).splitlines():
            if line.strip():
                print(line.replace(key, "[REDACTED]"), flush=True)
        console_bytes += end

    status("backfilling")
    while True:
        current = events(journal)
        if len(current) < processed:
            raise RuntimeError("Source journal was truncated")
        costs_path = run_dir / "costs.jsonl"
        costs = {c["epoch"]: c for c in events(costs_path)}
        for event in current[processed:]:
            # Epoch metrics are written before checkpoint/cost accounting.
            # Hold this event until its companion cost record is complete.
            if event["event"] == "epoch" and event["epoch"] not in costs:
                break
            index = processed + 1
            values = numeric_event(event, index)
            if values:
                run.log(values, step=index)
            last_batch = event["batch"]
            processed = index
        forward_console()
        status("streaming")
        qname = 'queue-state.json'
        queue = json.loads((DIRECTORY / qname).read_text())
        completed = {e["experiment"] for e in queue["completed"]}
        failed = {e["experiment"] for e in queue["failed"]}
        if identifier in completed or identifier in failed:
            forward_console(final=True)
            # Wait for the terminal bytes to drain before finishing.
            if console_bytes < (LOGS / f"{identifier}.console.log").stat().st_size:
                time.sleep(1)
                continue
            successful = identifier in completed and (run_dir / "COMPLETE").is_file()
            run.finish() if successful else run.finish(state="crashed")
            status("finished" if successful else "training_failed")
            return
        time.sleep(30)


def supervisor():
    configure()
    credentials()
    SYNC.mkdir(parents=True, exist_ok=True)
    lock = (SYNC / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    children, retry_after = {}, {}
    while True:
        states = {}
        for identifier in IDS:
            state_path = SYNC / f"{identifier}.json"
            state = json.loads(state_path.read_text()) if state_path.exists() else {"state": "waiting_for_training"}
            child = children.get(identifier)
            if child and child.poll() is not None:
                del children[identifier]
                retry_after[identifier] = time.time() + 60
                state["worker_exit_code"] = child.returncode
            run_dir = ROOT / "models/yolo26/runs" / f"{CAMPAIGN}-{identifier}"
            ready = (run_dir / "resolved.json").is_file() and (LOGS / f"{identifier}.jsonl").is_file()
            if (ready and identifier not in children and state["state"] not in {"finished", "training_failed"}
                    and time.time() >= retry_after.get(identifier, 0)):
                with (SYNC / f"{identifier}.upload.log").open("a") as stream:
                    children[identifier] = subprocess.Popen(
                        [sys.executable, "-u", "-B", __file__, "worker", "--experiment", identifier],
                        cwd=ROOT, env=os.environ.copy(), stdin=subprocess.DEVNULL,
                        stdout=stream, stderr=subprocess.STDOUT)
                state["worker_pid"] = children[identifier].pid
            states[identifier] = state
        write_json(SYNC / "supervisor.json", {"pid": os.getpid(), "updated": now(), "project": PROJECT,
                                                "experiments": states})
        if all(s["state"] in {"finished", "training_failed"} for s in states.values()):
            return
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("launch-stdin", "supervisor", "worker", "check-auth-stdin"))
    parser.add_argument("--experiment", choices=IDS)
    args = parser.parse_args()
    if args.mode in {"launch-stdin", "check-auth-stdin"}:
        os.environ["SWANLAB_API_KEY"] = sys.stdin.read().strip()
        configure()
        import swanlab

        api = swanlab.Api(api_key=credentials())
        project = api.project(PROJECT)
        # Force an authenticated read before creating anything.
        print(json.dumps({"project": project.path, "url": project.url, "sdk": swanlab.__version__}), flush=True)
        if args.mode == "check-auth-stdin":
            return
        SYNC.mkdir(parents=True, exist_ok=True)
        with (SYNC / "supervisor.log").open("a") as stream:
            process = subprocess.Popen([sys.executable, "-u", "-B", __file__, "supervisor"], cwd=ROOT,
                                       env=os.environ.copy(), stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps({"supervisor_pid": process.pid}), flush=True)
    elif args.mode == "worker":
        worker(args.experiment)
    else:
        supervisor()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        secret = os.environ.get("SWANLAB_API_KEY", "")
        message = str(error).replace(secret, "[REDACTED]") if secret else str(error)
        print(f"{type(error).__name__}: {message}", file=sys.stderr, flush=True)
        raise SystemExit(1)
