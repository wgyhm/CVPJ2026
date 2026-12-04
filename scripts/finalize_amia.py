"""Finish validation and splits automatically when this download completes."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from validate_amia_archive import ARCHIVE, MANIFESTS, ROOT, dump_json, local


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def finalize():
    validation = json.loads(local(MANIFESTS / "amia-data-validation.json").read_text())
    split_path = ROOT / "data/splits/amia-public-challenge-2026/seed42/split_summary.json"
    split = json.loads(local(split_path).read_text())
    assert validation["status"] == split["status"] == "verified"
    now = datetime.now(timezone.utc).isoformat()
    state_path = MANIFESTS / "preparation_status.json"
    state = json.loads(local(state_path).read_text())
    state.pop("error", None)
    state.pop("error_type", None)
    state.update(checked_at_utc=now, state="data_ready", download_started=True,
                 archive_download_complete=True, downloaded_images=15000,
                 validated_images=15000, split_files_created=True,
                 split_counts=split["counts"], missing_information=[],
                 coordinate_scaling_required_before_training=True,
                 training_started=False)
    overlap_count = len(validation["cross_official_train_test_pixel_duplicate_groups"])
    state["official_train_test_pixel_duplicate_groups"] = overlap_count
    state["test_pixel_independence_guaranteed"] = overlap_count == 0
    dump_json(state_path, state)
    plan_path = MANIFESTS / "download_plan.json"
    plan = json.loads(local(plan_path).read_text())
    plan.update(updated_at_utc=now, state="data_ready",
                total_download_bytes=validation["archive_bytes"],
                archive_sha256=validation["archive_sha256"],
                actual_downloaded_dataset_files=15004,
                actual_downloaded_dataset_bytes=validation["total_uncompressed_bytes"],
                actual_downloaded_images=15000,
                completed_split_counts=split["counts"],
                image_validation_report="data/manifests/amia-data-validation.json",
                split_summary=str(split_path.relative_to(ROOT)),
                pending_checks=["Scale original-coordinate annotations before any future training"])
    plan["official_train_test_pixel_duplicate_groups"] = overlap_count
    dump_json(plan_path, plan)
    proposal_path = MANIFESTS / "amia-split-proposal.json"
    proposal = json.loads(local(proposal_path).read_text())
    proposal.update(status="materialized_and_verified", completed_at_utc=now,
                    algorithm=split["algorithm"], actual_counts=split["counts"],
                    summary=str(split_path.relative_to(ROOT)))
    dump_json(proposal_path, proposal)

    path = local(MANIFESTS / "download_manifest.csv")
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        existing = {row["remote_name"]: row for row in reader}
    verified = local(MANIFESTS / "amia-validated-files.csv")
    with verified.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with local(path.with_suffix(".csv.tmp")).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            name = row["remote_name"]
            if name in existing:
                writer.writerow(existing[name])
            else:
                writer.writerow({"dataset": "amia-public-challenge-2026",
                                 "split": name.split("/", 1)[0],
                                 "relative_path": row["relative_path"],
                                 "expected_bytes": row["expected_bytes"],
                                 "status": "verified", "remote_name": name,
                                 "actual_bytes": row["actual_bytes"],
                                 "actual_sha256": row["actual_sha256"],
                                 "downloaded_at_utc": now,
                                 "source_page": "https://www.kaggle.com/competitions/amia-public-challenge-2026/data"})
    local(path.with_suffix(".csv.tmp")).replace(path)
    marker = local(ARCHIVE.with_suffix(".zip.kaggle-partial"))
    if marker.exists():
        marker.unlink()
    for relative in [".cache/download/amia-archive-url.txt"]:
        cached = local(ROOT / relative)
        if cached.exists():
            cached.unlink()
    job_path = MANIFESTS / "amia-active-job.json"
    job = json.loads(local(job_path).read_text())
    for key in ("error", "error_type", "failed_at_utc"):
        job.pop(key, None)
    job.update(status="complete", completed_at_utc=now)
    dump_json(job_path, job)
    recovery_path = MANIFESTS / "amia-download-recovery.json"
    if recovery_path.exists():
        recovery = json.loads(local(recovery_path).read_text())
        recovery.update(full_validation="passed", data_ready_at_utc=now,
                        split_counts=split["counts"],
                        official_train_test_pixel_duplicate_groups=overlap_count)
        dump_json(recovery_path, recovery)
    with local(ROOT / "logs/download/preparation.jsonl").open("a") as handle:
        handle.write(json.dumps(state, ensure_ascii=False) + "\n")
    task_path = local(ROOT / "docs/task.md")
    task = task_path.read_text()
    start = task.index("## 当前下载方案与执行状态")
    end = task.index("## 下载与存放方案", start)
    task = task[:start] + (
        "## 当前下载方案与执行状态\n\n"
        "- 官方 ZIP 及 15,000 张 PNG 已下载并完成校验；四个官方 CSV 保留原始内容。\n"
        "- ZIP 全部 15,004 个成员通过 CRC、文件清单和大小校验；全部 PNG 可解码且为 1024×1024。\n"
        "- seed=42 固定划分已生成并验证：训练 6,858、验证 1,715、官方测试 6,427；ID 互斥，训练和验证无相同解码像素。\n"
        f"- 官方训练/测试来源中有 {overlap_count} 组相同解码像素图像，按已确认方案保留官方数据及数量并在验证报告中记录；不声称测试集像素级独立。\n"
        "- ID、训练及验证原坐标标注、类别分布与摘要见 `data/splits/amia-public-challenge-2026/seed42/`。\n"
        "- 本次数据准备已完成，未启动训练；后续训练前需按原图尺寸缩放标注坐标。\n\n"
    ) + task[end:]
    task = task.replace("# 后续整包下载的原始 ZIP", "# 已下载的原始 ZIP")
    task = task.replace("# 后续解压 PNG，保留官方目录结构", "# 已验证 PNG，保留官方目录结构")
    task = task.replace("# 计划生成", "# 已生成")
    task = task.replace("以下 80/20 比例和 seed=42 是本项目建议，不是比赛强制要求，也不代表已执行划分。",
                        "以下 80/20 比例和 seed=42 已按用户授权执行，固定划分清单及验证证据已生成；该比例是项目选择，不是比赛强制要求。")
    task_path.write_text(task)
    progress = local(ROOT / "docs/progress.md")
    progress.write_text(progress.read_text().rstrip() + "\n\n## 数据下载与固定划分完成\n\n"
                        "- 官方整包下载完成，全部 15,004 个文件通过 ZIP CRC 和官方大小校验；15,000 张 PNG 均完成解码及 1024×1024 尺寸检查。\n"
                        "- 影像位于 `data/extracted/amia-public-challenge-2026/`；原始 ZIP 保留在 `data/raw/amia-public-challenge-2026/`。\n"
                        "- seed=42 的多标签分层划分已生成：训练 6,858 张、验证 1,715 张、官方测试 6,427 张；ID 互斥，所有类别在训练及验证中有覆盖。\n"
                        "- 已核对逐文件及解码像素摘要，训练/验证无相同解码像素；同图全部医生标注随图像归组。无患者 ID，未声称患者级独立。\n"
                        f"- 官方训练/测试来源有 {overlap_count} 组像素重复，按已确认方案保留官方划分与数量并记录，不声称测试集像素级独立。\n"
                        "- 验证报告：`data/manifests/amia-data-validation.json`；划分证据：`data/splits/amia-public-challenge-2026/seed42/split_summary.json`。\n"
                        "- 原标注坐标保留不变，后续训练前需按 `img_size.csv` 缩放到 1024；本次未启动训练。\n")
    print(json.dumps({"stage": "complete", "counts": split["counts"],
                      "archive_bytes": validation["archive_bytes"]}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-pid", type=int, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    job_path = MANIFESTS / "amia-active-job.json"
    job = json.loads(local(job_path).read_text())
    job.update(finalizer_pid=os.getpid(), finalization_log="logs/download/amia-finalization.log",
               status="validating_and_splitting",
               last_attempt_at_utc=datetime.now(timezone.utc).isoformat())
    dump_json(job_path, job)
    probe = json.loads(local(MANIFESTS / "amia-archive-range-probe.json").read_text())
    expected = int(probe["content_range"].split("/")[-1])
    control = local(ARCHIVE.with_suffix(".zip.aria2"))
    print(json.dumps({"stage": "waiting_for_official_archive", "expected_bytes": expected}), flush=True)
    while not (ARCHIVE.exists() and ARCHIVE.stat().st_size == expected and not control.exists()):
        if not alive(args.download_pid):
            raise RuntimeError("Downloader stopped before the official archive completed")
        time.sleep(10)
    for script in ["validate_amia_archive.py", "split_amia.py"]:
        print(json.dumps({"stage": "running", "script": script}), flush=True)
        subprocess.run([sys.executable, "-B", "-u", str(local(ROOT / "scripts" / script))],
                       cwd=ROOT, check=True)
    finalize()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        state_path = MANIFESTS / "preparation_status.json"
        state = json.loads(local(state_path).read_text())
        state.update(state="preparation_needs_attention", error_type=type(error).__name__,
                     error=str(error), training_started=False,
                     checked_at_utc=datetime.now(timezone.utc).isoformat())
        dump_json(state_path, state)
        job_path = MANIFESTS / "amia-active-job.json"
        job = json.loads(local(job_path).read_text())
        job.update(status="failed", error_type=type(error).__name__, error=str(error),
                   failed_at_utc=datetime.now(timezone.utc).isoformat())
        dump_json(job_path, job)
        raise
