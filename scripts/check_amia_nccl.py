"""Communication-only NCCL witness on explicit GPUs; never starts model training."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import time

from amia_data import ROOT, local
from amia_model_task import TASKS, configure_runtime


def worker(rank, output, count):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    result = {"rank": rank, "pid": os.getpid(), "training": False,
              "uuid": str(torch.cuda.get_device_properties(rank).uuid)}
    try:
        dist.init_process_group("nccl", rank=rank, world_size=count, timeout=timedelta(seconds=30),
                                device_id=torch.device("cuda", rank))
        tensor = torch.empty(1 << 20, dtype=torch.float32, device=f"cuda:{rank}")
        for _ in range(3):
            tensor.fill_(rank + 1)
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(10):
            tensor.fill_(rank + 1)
            dist.all_reduce(tensor)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        error = float((tensor - count * (count + 1) / 2).abs().max())
        assert error == 0, error
        result.update(passed=True, world_size=count, payload_MiB=4, iterations=10,
                      mean_allreduce_ms=elapsed * 100, maximum_error=error)
    except Exception as exc:
        result.update(passed=False, error=repr(exc))
        raise
    finally:
        (Path(output) / f"rank{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New project-local evidence directory")
    args = parser.parse_args()
    devices = args.devices.split(",")
    if len(set(devices)) != len(devices) or not all(d.isdigit() for d in devices):
        parser.error("Use a comma-separated list of unique physical GPU indices")
    output = local(args.output)
    output.mkdir(parents=True, exist_ok=False)
    configure_runtime(TASKS["yolov8s"])
    os.environ["CUDA_VISIBLE_DEVICES"] = args.devices
    import torch

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.multiprocessing.spawn(worker, args=(str(output), len(devices)), nprocs=len(devices), join=True)
    results = [json.loads((output / f"rank{i}.json").read_text()) for i in range(len(devices))]
    assert all(row["passed"] for row in results)
    report = {"devices": devices, "world_size": len(devices), "passed": True,
              "model_training_started": False, "workers": results}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
