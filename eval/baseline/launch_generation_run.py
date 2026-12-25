#!/usr/bin/env python3
"""Host-side launcher for one isolated, physical-GPU0 generation process.

Usage: python3 launch_generation_run.py <run-root> -- [runner arguments ...]
The host wrapper records machine-local proc evidence, checks GPU0 and Docker
at launch, then keeps the host process alive until docker run exits. Attach and
attestation are new for every invocation; existing artifacts are never reused.
An unused GPU is not an exclusive lease: inspect snapshots in each run record.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

HOSTNAME = "reexen-h100-03"
IMAGE = "zrk/mindlm-pretrain:20261127-cu130-fa4"
IMAGE_ID = "sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c"
GPU_UUID = "GPU-4013b751-17e0-4ac6-0d1c-b3ddfd7a9200"


def capture(command):
    return subprocess.check_output(command, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.runner_args or "--output-dir" not in args.runner_args:
        parser.error("explicit fresh --output-dir is required")
    if socket.gethostname() != HOSTNAME:
        raise ValueError("run this host-side wrapper on reexen-h100-03 only")
    actual_image = capture(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"])
    if actual_image != IMAGE_ID:
        raise ValueError(f"image ID mismatch: {actual_image}")
    gpu = capture(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
                   "--format=csv,noheader", "--id=0"])
    compute = capture(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                       "--format=csv,noheader", "--id=0"])
    fields = [field.strip() for field in gpu.split(",")]
    if fields[:3] != ["0", GPU_UUID, "NVIDIA H100"] or fields[3] != "0 MiB" or fields[4] != "0 %" or compute:
        raise ValueError(f"physical GPU0 is not observably idle: gpu={gpu!r}, compute={compute!r}")
    root = args.run_root.resolve(strict=True)
    (root / "logs").mkdir(exist_ok=True)
    launch_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:10]
    attach = root / "attach" / launch_id
    attach.mkdir(parents=True)
    os.chdir(attach)
    output_index = args.runner_args.index("--output-dir")
    output_arg = args.runner_args[output_index + 1]
    output = Path(output_arg)
    if output.is_absolute():
        try:
            relative_output = output.relative_to("/results")
        except ValueError as error:
            raise ValueError("absolute --output-dir must be below /results/") from error
    else:
        relative_output = output
        args.runner_args[output_index + 1] = str(Path("/results") / output)
    if (not relative_output.parts or relative_output.is_absolute()
            or ".." in relative_output.parts or "results" in relative_output.parts[:-1]
            or (root / "results" / relative_output).exists()):
        raise ValueError("--output-dir must be a new child of results/")
    launch = {"launch_id": launch_id, "hostname": HOSTNAME, "host_pid": os.getpid(),
              "host_mountinfo_audit": Path("/proc/self/mountinfo").read_text(),
              "host_mount_namespace": os.readlink(f"/proc/{os.getpid()}/ns/mnt"),
              "host_proc_dev_inode": capture(["stat", "-Lc", "%d:%i", "/proc"]),
              "image_id": IMAGE_ID, "physical_gpu": "GPU0", "physical_gpu_uuid": GPU_UUID,
              "host_launch_argv": [str(Path(__file__).resolve()), str(root), *args.runner_args],
              "visible_device_count": 1, "gpu_before": fields,
              "compute_before": compute.splitlines() if compute else [],
              "host_argv": sys.argv, "created_utc": launch_id[:15]}
    (attach / "host-attestation.json").write_text(json.dumps(launch, indent=2) + "\n")
    (attach / "runner-argv.json").write_text(json.dumps(args.runner_args, indent=2) + "\n")
    command = [
        "docker", "run", "--rm", "--network", "none", "--hostname", HOSTNAME,
        "--pid=host", "--security-opt", "apparmor=unconfined",
        "--name", "mindlm-eval-" + launch_id.lower(), "--gpus", "device=0",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "BENCHMARK_HOSTNAME=" + HOSTNAME, "-e", "BENCHMARK_IMAGE_ID=" + IMAGE_ID,
        "-e", "BENCHMARK_PHYSICAL_GPU=GPU0", "-e", "BENCHMARK_LAUNCH_ID=" + launch_id,
        "-e", "BENCHMARK_ATTESTATION=/attestation/host-attestation.json",
        "-e", "BENCHMARK_CODE_ROOT=/code",
        "-v", str(root / "code") + ":/code:ro", "-v", str(root / "weights") + ":/weights:ro",
        "-v", str(root / "results") + ":/results:rw", "-v", str(attach) + ":/attestation:ro",
        "-v", "/proc:/host-proc:ro", "-v", "/data/runke.zhong/MindLM:/mindlm-assets:ro",
        "-v", str(root / "logs") + ":/logs:rw", "sha256:" + IMAGE_ID.removeprefix("sha256:"),
        "python3", "/code/eval/baseline/run_generation_baseline.py", *args.runner_args,
    ]
    log_path = root / "logs" / (launch_id + ".log")
    (attach / "docker-argv.json").write_text(json.dumps(command, indent=2) + "\n")
    with log_path.open("x") as log:
        print(f"__LAUNCH__ id={launch_id} log={log_path}", flush=True)
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    final = {"exit_code": result.returncode, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "gpu_after": capture(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                                    "--format=csv,noheader", "--id=0"]),
             "compute_after": capture(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                                        "--format=csv,noheader", "--id=0"]).splitlines()}
    (attach / "exit.json").write_text(json.dumps(final, indent=2) + "\n")
    (attach / "exit_code").write_text(str(result.returncode) + "\n")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
