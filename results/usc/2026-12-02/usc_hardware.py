"""Compile, submit once, and collect the three USC Fez sampler jobs for this run."""

from contextlib import contextmanager, redirect_stderr
from datetime import datetime, timezone
import fcntl
from functools import wraps
import gzip
import hashlib
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import time
import warnings

from qiskit import qpy
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2


SHOTS = 1000
PACK_SIZES = {4: 8, 8: 24, 16: 64}
BACKEND = "ibm_fez"


class HardwareRunError(RuntimeError):
    """A safe-to-display message about the local checkpoint or remote job."""


def _private_runtime(function):
    """Keep Runtime diagnostics and exception text out of notebook outputs."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        disabled = logging.root.manager.disable
        try:
            logging.disable(logging.CRITICAL)
            with open(os.devnull, "w") as null, redirect_stderr(null), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return function(*args, **kwargs)
        except HardwareRunError:
            raise
        except Exception as exc:
            detail = f"{function.__name__} stopped ({type(exc).__name__})."
            flags = ("quota", "usage limit", "time limit", "cost limit", "insufficient", "403", "401", "429")
            matches = [f for f in flags if f in str(exc).lower()]
            if matches:
                detail += " IBM diagnostic: " + ", ".join(matches)
        finally:
            logging.disable(disabled)
        raise HardwareRunError(detail)
    return wrapped


def _checked_instance(service, target):
    instance = service.active_instance()
    if target.name != BACKEND or not instance or target._instance != instance or service.is_local:
        raise HardwareRunError("Expected the verified USC instance and its live ibm_fez backend.")
    return instance


@contextmanager
def _lock(folder):
    with (folder / ".hardware.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


@contextmanager
def _atomic(path):
    """Sync data before replacing the destination, including the parent directory."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name,
                                     delete=False) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(tmp, path)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            tmp.unlink(missing_ok=True)


def _write_json(path, value):
    with _atomic(path) as handle:
        handle.write((json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def _read(path):
    return json.loads(path.read_text())


def _hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _keys(n):
    return [(y, j) for y in range(n) for j in range(math.ceil(math.sqrt(n)))]


def _job_tag(folder, n):
    # The dated run directory provides a stable identity if a process dies before saving its ID.
    tag = hashlib.sha256(folder.name.encode()).hexdigest()[:20]
    return f"ee520-usc-{tag}-N{n}"


def _qpy_path(folder, n):
    return folder / f"hardware_N{n}.qpy.gz"


def _manifest(folder):
    return folder / "hardware-plan.json"


@_private_runtime
def prepare_hardware(folder, service, target, arrays, search_circuit, seed):
    """Persist and reload the exact ISA circuits (in notebook threshold/step order)."""
    folder = Path(folder)
    instance = _checked_instance(service, target)
    if set(arrays) != set(PACK_SIZES) or any(len(arrays[n]) != n for n in PACK_SIZES):
        raise HardwareRunError("Unexpected arrays. Expected 4, 8 and 16 entries.")
    plan = {
        "account": "USC",
        "instance_sha256": hashlib.sha256(instance.encode()).hexdigest(),
        "backend": BACKEND,
        "arrays": {str(n): list(arrays[n]) for n in PACK_SIZES},
        "shots_per_circuit": SHOTS,
        "seed_transpiler": seed,
        "optimization_level": 3,
        "job_tags": {str(n): _job_tag(folder, n) for n in PACK_SIZES},
    }
    batches = {}
    with _lock(folder):
        archive = _manifest(folder)
        if archive.exists():
            saved = _read(archive)
            if any(saved.get(k) != v for k, v in plan.items()):
                raise HardwareRunError("The run directory's hardware plan differs from this request.")
        else:
            if any(folder.glob("hardware_N*")):
                raise HardwareRunError("Existing hardware files have no matching run plan.")
            saved = {**plan, "qpy_sha256": {}, "prepared_with": {
                pkg: version(pkg) for pkg in ("qiskit", "qiskit-ibm-runtime", "qiskit-aer")
            }}
            _write_json(archive, saved)
        manager = None
        for n in PACK_SIZES:
            keys = _keys(n)
            path = _qpy_path(folder, n)
            digest = saved["qpy_sha256"].get(str(n))
            if digest is None:
                if any(folder.glob(f"hardware_N{n}.submit*")) or (folder / f"hardware_N{n}.job-id").exists():
                    raise HardwareRunError(f"N={n} has submission evidence without a QPY checksum.")
                if manager is None:
                    manager = generate_preset_pass_manager(backend=target, optimization_level=3, seed_transpiler=seed)
                compiled = manager.run([search_circuit(arrays[n], y, j) for y, j in keys], num_processes=1)
                for (y, j), circuit in zip(keys, compiled, strict=True):
                    circuit.metadata = {**(circuit.metadata or {}), "ee520_n": n, "ee520_y": y, "ee520_j": j}
                with _atomic(path) as handle:
                    with gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as compressed:
                        qpy.dump(compiled, compressed)
                saved["qpy_sha256"][str(n)] = _hash(path)
                _write_json(archive, saved)
            elif not path.is_file() or _hash(path) != digest:
                raise HardwareRunError(f"N={n} QPY missing or changed since compilation.")
            with gzip.open(path, "rb") as handle:
                circuits = qpy.load(handle)
            if len(circuits) != PACK_SIZES[n]:
                raise HardwareRunError(f"N={n} QPY has an unexpected circuit count.")
            batches[n] = dict(zip(keys, circuits, strict=True))
    return batches


def _check_job(job, instance, tags, n):
    backend = job.backend()
    if job.instance != instance or backend is None or backend.name != BACKEND:
        raise HardwareRunError(f"N={n} job belongs to a different backend or allocation.")
    if not set(tags).issubset(job.tags or ()):
        raise HardwareRunError(f"N={n} job tags differ from the run and its compiled circuits.")


@_private_runtime
def submit_hardware(folder, service, target, batches):
    """Use the tagged IBM history and durable local receipts before creating each job."""
    folder = Path(folder)
    instance = _checked_instance(service, target)
    jobs = {}
    with _lock(folder):
        plan = _read(_manifest(folder))
        if set(batches) != set(PACK_SIZES):
            raise HardwareRunError("Unexpected hardware batch sizes.")
        for n, expected_count in PACK_SIZES.items():
            batch = batches[n]
            if len(batch) != expected_count or list(batch) != _keys(n):
                raise HardwareRunError(f"N={n} batch differs from the planned threshold and step order.")
            digest = plan["qpy_sha256"][str(n)]
            if _hash(_qpy_path(folder, n)) != digest:
                raise HardwareRunError(f"N={n} circuit archive has changed since preparation.")
            tag = plan["job_tags"][str(n)]
            tags = [tag, f"qpy-{digest[:24]}"]
            receipt = folder / f"hardware_N{n}.job-id"
            intent = folder / f"hardware_N{n}.submit.json"
            data_file = folder / f"hardware_N{n}.json"
            history = service.jobs(limit=2, instance=instance, backend_name=BACKEND, job_tags=[tag])
            if len(history) > 1:
                raise HardwareRunError(f"IBM returned multiple jobs for the same N={n} run tag.")
            if receipt.exists():
                job_id = receipt.read_text().strip()
                if history and job_id != history[0].job_id():
                    raise HardwareRunError(f"N={n} receipt conflicts with IBM's tagged history.")
                job = history[0] if history else service.job(job_id)
                _check_job(job, instance, tags, n)
            else:
                if history:
                    job = history[0]
                    _check_job(job, instance, tags, n)
                else:
                    if intent.exists() or data_file.exists():
                        raise HardwareRunError(
                            f"N={n} already has submission evidence. IBM has not returned its tagged job yet. "
                            f"Check the same run again with tag {tag} before any retry."
                        )
                    if service.backend(BACKEND)._instance != instance:
                        raise HardwareRunError("The Runtime backend lookup selected a different allocation.")
                    sampler = SamplerV2(mode=target, options={"environment": {"job_tags": tags}})
                    _write_json(intent, {"job_tags": tags, "qpy_sha256": digest,
                                         "started_utc": datetime.now(timezone.utc).isoformat()})
                    job = sampler.run(list(batch.values()), shots=SHOTS)
                # The first operation after the SDK returns is a durable job ID write.
                with _atomic(receipt) as handle:
                    handle.write((job.job_id() + "\n").encode())
            _check_job(job, instance, tags, n)
            jobs[n] = job
            print(f"N={n}  {BACKEND}  {jobs[n].job_id()}  {expected_count} circuits × {SHOTS} shots", flush=True)
    return jobs


def _collect_counts(job, n, batch, plan):
    result = job.result()
    if len(result) != PACK_SIZES[n]:
        raise HardwareRunError(f"N={n} IBM result has an unexpected circuit count.")
    records = []
    for ((y, j), circuit), pub in zip(batch.items(), result, strict=True):
        bits = pub.data.meas
        counts = bits.get_counts()
        if (bits.num_shots != SHOTS or sum(counts.values()) != SHOTS
            or any(not isinstance(k, str) or len(k) != n.bit_length()-1 or set(k) - {"0", "1"}
                   or not isinstance(v, int) or v < 0 for k, v in counts.items())):
            raise HardwareRunError(f"N={n}, threshold index {y}, steps {j} has unexpected counts or shots.")
        meta = (pub.metadata or {}).get("circuit_metadata") or {}
        if any(k in meta and meta[k] != v for k, v in circuit.metadata.items() if k.startswith("ee520_")):
            raise HardwareRunError(f"N={n} returned circuit order differs from the submitted order.")
        records.append({"y": y, "j": j, "cz": circuit.count_ops().get("cz", 0),
                        "depth": circuit.depth(), "counts": counts})
    return {"backend": BACKEND, "account": "USC", "instance_sha256": plan["instance_sha256"],
            "job_id": job.job_id(), "job_tags": job.tags, "array": plan["arrays"][str(n)],
            "qpy_sha256": plan["qpy_sha256"][str(n)], "shots": SHOTS,
            "total_shots": SHOTS * len(result), "circuits": records}


@_private_runtime
def collect_hardware(folder, service, target, batches, jobs):
    """Save each successful job's counts and wait for IBM's final QPU usage."""
    folder = Path(folder)
    instance = _checked_instance(service, target)
    plan = _read(_manifest(folder))
    hardware = {}
    last_state = {}
    while len(hardware) < len(jobs):
        for n, job in jobs.items():
            if n in hardware:
                continue
            _check_job(job, instance, [plan["job_tags"][str(n)], "qpy-" + plan["qpy_sha256"][str(n)][:24]], n)
            state = job.status()
            if state != last_state.get(n):
                print(f"N={n}  {job.job_id()}  {state}", flush=True)
                last_state[n] = state
            if state in {"ERROR", "CANCELLED"}:
                raise HardwareRunError(f"N={n} job {job.job_id()} reached {state}. Its receipt is preserved.")
            if state != "DONE":
                continue
            archive = folder / f"hardware_N{n}.json"
            with _lock(folder):
                if archive.exists():
                    record = _read(archive)
                    if record["job_id"] != job.job_id() or record["qpy_sha256"] != plan["qpy_sha256"][str(n)]:
                        raise HardwareRunError(f"N={n} saved data and verified hardware job differ.")
                else:
                    record = _collect_counts(job, n, batches[n], plan)
                    record.update(qpu_seconds=None, usage_status="pending")
                    _write_json(archive, record)
                if record["qpu_seconds"] is None:
                    usage = job.metrics().get("usage", {})
                    status = str(usage.get("status") or "pending").lower()
                    seconds = usage.get("qpu_charge_time_seconds")
                    if status != "pending" and isinstance(seconds, (float, int)) and seconds >= 0:
                        record.update(qpu_seconds=seconds, usage_status=status)
                        _write_json(archive, record)
                if record["qpu_seconds"] is not None:
                    hardware[n] = record
                    print(f"N={n}  {record['total_shots']} hardware shots verified  "
                          f"{record['qpu_seconds']} QPU seconds", flush=True)
        if len(hardware) < len(jobs):
            time.sleep(20)
    return hardware


def run_hardware(folder, service, target, arrays, search_circuit, seed):
    try:
        batches = prepare_hardware(folder, service, target, arrays, search_circuit, seed)
        jobs = submit_hardware(folder, service, target, batches)
        return batches, collect_hardware(folder, service, target, batches, jobs)
    except HardwareRunError:
        raise
    except Exception as err:
        # SDK exceptions can include account details. Reconnect and recover via receipts and tags.
        raise HardwareRunError(f"Hardware operation stopped ({type(err).__name__}). "
                               "Rerun from this directory to reconcile IBM history and saved receipts.") from None
