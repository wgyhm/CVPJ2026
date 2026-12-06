"""Stream one training journal to SwanLab in a separate process."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time

from amia_data import ROOT, local
from amia_model_task import TASKS


def trainer_alive(pid):
    try:
        os.kill(pid, 0)
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (ProcessLookupError, FileNotFoundError):
        return False


def read_run_config(journal, pid):
    """Wait for the complete start record; cloud metadata comes from the trainer."""
    while True:
        if journal.is_file():
            with journal.open(encoding="utf-8") as stream:
                line = stream.readline()
            if line.endswith("\n"):
                event = json.loads(line)
                if event["event"] != "start" or not event.get("config"):
                    raise ValueError("Expected a training start event with actual run configuration")
                return event["config"]
        if not trainer_alive(pid):
            raise RuntimeError("Training exited before creating its start record")
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=TASKS)
    parser.add_argument("--journal", required=True, type=Path)
    parser.add_argument("--trainer-log", required=True, type=Path, help="Trainer stdout/stderr log to mirror")
    parser.add_argument("--pid", required=True, type=int, help="PID of the detached trainer")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workspace", default="wgyhm")
    parser.add_argument("--project", default="CVPJ")
    parser.add_argument("--key-file", type=Path, default=ROOT / "swanlab_api_key.md")
    args = parser.parse_args()
    task = TASKS[args.model]
    journal = local(args.journal)
    trainer_log = local(args.trainer_log)
    logdir = local(task.directory / "logs/swanlab")
    logdir.mkdir(parents=True, exist_ok=True)
    for key, path in {
        "SWANLAB_ROOT": ROOT / ".config/swanlab", "SWANLAB_LOG_DIR": logdir,
        "XDG_CACHE_HOME": ROOT / ".cache", "TMPDIR": ROOT / ".cache/tmp",
    }.items():
        local(path).mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ["NETRC"] = str(ROOT / ".config/swanlab/.netrc")
    api_key = os.environ.get("SWANLAB_API_KEY", "").strip()
    if not api_key:
        key_file = local(args.key_file)
        if not key_file.is_file():
            raise FileNotFoundError("Configure SWANLAB_API_KEY or project-local swanlab_api_key.md")
        api_key = key_file.read_text().strip()
    if not api_key:
        raise ValueError("SwanLab API key is empty")
    os.environ["SWANLAB_API_KEY"] = api_key
    bypass = ",".join(filter(None, (os.environ.get("NO_PROXY", ""), "swanlab.cn", ".swanlab.cn")))
    os.environ.update(NO_PROXY=bypass, no_proxy=bypass)

    import swanlab

    config = read_run_config(journal, args.pid)
    name = f"{task.title} · {config['imgsz']} · e{config['epochs']} · seed{config['seed']}"
    if config.get("bounded_validation_segment"):
        name += f" · check {config['planned_segment_epochs']} epoch(s)"
    settings = swanlab.Settings(terminal={"proxy_type": "stdout"}, probe={
        "hardware": False, "runtime": False, "requirements": False, "conda": False,
        "git": False, "swanlab": False, "monitor": False, "monitor_disk_dir": str(ROOT),
    })
    status = local(journal.with_suffix(".swanlab.json"))
    saved = json.loads(status.read_text()) if status.is_file() else {}
    if saved and saved["id"] != args.run_id:
        raise ValueError("This journal is already associated with another SwanLab run")
    processed = saved.get("events_logged", 0)
    console_bytes = saved.get("console_bytes", 0)
    run = swanlab.init(
        workspace=args.workspace, project=args.project, name=name, id=args.run_id, resume="allow",
        mode="online", on_online_error="raise", log_dir=str(logdir), settings=settings,
        config=config,
    )
    if run.mode not in ("online", "cloud"):
        raise RuntimeError(f"SwanLab run did not enter online mode: {run.mode}")

    def record(state, batch):
        data = {"state": state, "id": run.id, "url": run.url, "trainer_pid": args.pid,
                "workspace": args.workspace, "project": args.project, "config": config,
                "events_logged": processed, "console_bytes": console_bytes, "last_batch": batch,
                "time": datetime.now(timezone.utc).isoformat()}
        tmp = status.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(status)

    batch = saved.get("last_batch", 0)
    record("connected", batch)
    print(f"Connected {task.title}: {run.url}", flush=True)
    with journal.open(encoding="utf-8") as stream, trainer_log.open("rb") as output:
        output.seek(console_bytes)
        ansi = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

        def forward_console(final=False):
            nonlocal console_bytes
            chunk = output.read()
            if not final:
                end = max(chunk.rfind(b"\n"), chunk.rfind(b"\r")) + 1
                output.seek(end - len(chunk), os.SEEK_CUR)
                chunk = chunk[:end]
            lines = ansi.sub("", chunk.decode("utf-8", errors="replace")).splitlines()
            for line in lines:
                if line.strip():
                    print(line.rstrip(), flush=True)
            console_bytes = output.tell()

        for _ in range(processed):
            if not stream.readline():
                raise ValueError("The metrics journal was truncated since the last upload")
        while True:
            forward_console()
            offset = stream.tell()
            line = stream.readline()
            if not line.endswith("\n"):
                stream.seek(offset)
                if not trainer_alive(args.pid):
                    forward_console(final=True)
                    run.finish(state="crashed")
                    record("trainer_exited_without_end", batch)
                    return
                time.sleep(2)
                continue
            event = json.loads(line)
            batch = event["batch"]
            values = {k: v for k, v in event["metrics"].items() if math.isfinite(v)}
            if event["event"] in ("start", "batch"):
                values.update({"progress/optimizer_steps": event["optimizer_steps"], "progress/batches": batch})
                for key in ("segment_optimizer_steps", "segment_batches"):
                    if key in event:
                        values[f"progress/{key}"] = event[key]
            if event["event"] == "epoch":
                values["epoch/index"] = event["epoch"]
            if values:
                run.log(values, step=batch)
            processed += 1
            if event["event"] == "end":
                while trainer_alive(args.pid):
                    forward_console()
                    time.sleep(1)
                forward_console(final=True)
                run.finish()
                record("finished", batch)
                return
            record("streaming", batch)


if __name__ == "__main__":
    main()
