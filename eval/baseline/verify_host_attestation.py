"""Verify host launch liveness, argv and immutable execution identity.

Docker bind-mounts a single attach directory at /attestation and the host proc
at /host-proc. /host-proc/<host-pid>/root resolves the live launcher's actual
host filesystem, rather than an env-declared alias. Namespace and dynamic
mountinfo snapshots are audit-only, never required to be identical.
"""
import json
import os
from pathlib import Path
import socket


ATTESTATION = Path("/attestation/host-attestation.json")


def validate_host_attestation(record, host_proc="/host-proc", self_mountinfo=None,
                              rooted_path=None):
    resolve = rooted_path or Path
    attestation = resolve(ATTESTATION)
    if os.environ.get("BENCHMARK_ATTESTATION") != str(ATTESTATION):
        raise ValueError("unexpected host attestation mount path")
    root = resolve(host_proc)
    required = {
        "hostname": "reexen-h100-03",
        "image_id": "sha256:a199eb7de4e36e74105a2db39928f93a2b166f9892c101582ad88e4ba54ac78c",
        "physical_gpu": "GPU0",
        "physical_gpu_uuid": "GPU-4013b751-17e0-4ac6-0d1c-b3ddfd7a9200",
        "visible_device_count": 1,
    }
    if not record.get("launch_id"):
        raise ValueError("attestation launch_id is missing")
    for key, expected in required.items():
        if record.get(key) != expected:
            raise ValueError(f"attestation {key} does not match the frozen execution contract")
    if socket.gethostname() != record["hostname"]:
        raise ValueError("in-container hostname does not match the host launch contract")
    for key, expected in (("BENCHMARK_HOSTNAME", record["hostname"]),
                          ("BENCHMARK_IMAGE_ID", record["image_id"]),
                          ("BENCHMARK_PHYSICAL_GPU", record["physical_gpu"]),
                          ("BENCHMARK_LAUNCH_ID", record["launch_id"])):
        if os.environ.get(key) != expected:
            raise ValueError(f"{key} does not match the host-generated launch record")
    host_pid = record.get("host_pid")
    if type(host_pid) is not int or host_pid <= 0:
        raise ValueError("attestation host_pid is missing")
    actual = f"{root.stat().st_dev}:{root.stat().st_ino}"
    if record.get("host_proc_dev_inode") != actual:
        raise ValueError("inconsistent host host_proc_dev_inode")
    if not attestation.is_file() or json.loads(attestation.read_text(encoding="utf-8")) != record:
        raise ValueError("mounted host attestation differs from the supplied launch record")

    live = root / str(host_pid)
    cwd = live / "cwd"
    host_root = live / "root"
    cwd_target = Path(os.readlink(cwd))
    if not cwd_target.is_absolute():
        raise ValueError("host proc cwd is not an absolute host-namespace path")
    # A proc cwd link is absolute in the *host* namespace. Joining it to the
    # live proc root also makes that namespace boundary explicit on macOS test
    # fixtures, where /proc itself is synthetic.
    live_cwd = host_root / cwd_target.relative_to("/")
    through_host = live_cwd / attestation.name
    if not through_host.is_file():
        raise ValueError("host launcher cwd is not this run's attestation directory")
    if not through_host.samefile(attestation) or through_host.read_bytes() != attestation.read_bytes():
        raise ValueError("host launcher cwd does not expose the same attestation file")

    argv = (live / "cmdline").read_bytes().split(b"\0")
    if argv and argv[-1] == b"":
        argv.pop()
    argv = [arg.decode("utf-8", errors="strict") for arg in argv]
    expected = record.get("host_launch_argv")
    if (not argv or not isinstance(expected, list) or len(expected) < 3
            or any(type(arg) is not str for arg in expected)
            or not Path(expected[0]).is_absolute() or not Path(expected[1]).is_absolute()):
        raise ValueError("host launcher argv is incomplete")
    if Path(argv[0]).name != "python3" and not Path(argv[0]).name.startswith("python3."):
        raise ValueError("host attesting process is not a Python launcher")
    if argv[1:] != expected:
        raise ValueError("host launcher argv does not match the live attesting process")
    launcher, run_root = map(Path, expected[:2])
    if launcher != run_root / "code/eval/baseline/launch_generation_run.py":
        raise ValueError("host launcher is outside its recorded run-root/code tree")
    host_root = live / "root"
    running_code = resolve("/code")
    if not running_code.samefile(Path(__file__).resolve().parents[2]):
        raise ValueError("running benchmark is not from the fixed read-only /code mount")
    if not (host_root / run_root.relative_to("/") / "code").samefile(running_code):
        raise ValueError("host-launch code does not match the mounted read-only code")
    host_launcher = host_root / launcher.relative_to("/")
    if not host_launcher.is_file() or not host_launcher.samefile(running_code / "eval/baseline/launch_generation_run.py"):
        raise ValueError("host launcher file differs from the mounted benchmark launcher")
    host_root = live / "root"
    live_cwd = host_root / Path(os.readlink(cwd)).relative_to("/")
    if not live_cwd.is_dir():
        raise ValueError("host proc cwd does not resolve within the host filesystem")
    if json.loads((live_cwd / "runner-argv.json").read_text(encoding="utf-8")) != expected[2:]:
        raise ValueError("runner argv differs from the host-launch evidence")
    if not (host_root / run_root.relative_to("/") / "attach").samefile(live_cwd.parent):
        raise ValueError("host launcher cwd is not under its declared attach directory")

    # Do not require byte-identical mountinfo or equal namespace IDs.
    mounts = [line for line in record.get("host_mountinfo_audit", "").splitlines()
              if " /proc " in line]
    self_mounts = self_mountinfo if self_mountinfo is not None else Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    if " /attestation " not in self_mounts or " /host-proc " not in self_mounts:
        raise ValueError("required host evidence mounts are absent")
    if not mounts or any(" - proc proc " not in line for line in mounts):
        raise ValueError("host mountinfo lacks a real procfs mount at /proc")
    return record
