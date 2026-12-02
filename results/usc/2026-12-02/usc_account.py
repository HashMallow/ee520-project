"""Access the USC allocation identified by the experiment owner."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import logging
import os
import re
import warnings

from qiskit_ibm_runtime import QiskitRuntimeService


PROFILE = "default-ibm-quantum-platform"
BACKEND = "ibm_fez"
EXPECTED_INSTANCE_HASH = "3101d9314c831997e6ac0283d9ca54b638f7b9ed6808980fa185197db2f607f3"


class AccessCheckError(RuntimeError):
    """A message safe to show in the run notebook."""


def connect():
    """Return a Runtime service and real backend pinned to the same USC CRN."""
    previous = logging.root.manager.disable
    message = None
    try:
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w") as null, redirect_stdout(null), redirect_stderr(null), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            accounts = QiskitRuntimeService.saved_accounts(name=PROFILE)
            instance = accounts.get(PROFILE, {}).get("instance") or ""
            # Pin the owner-identified USC instance across kernel restarts.
            if sha256(instance.encode()).hexdigest() != EXPECTED_INSTANCE_HASH:
                raise AccessCheckError("The saved default profile no longer matches the designated USC instance.")
            service = QiskitRuntimeService(name=PROFILE, instance=instance)
            instances = [x for x in service.instances() if x.get("crn") == instance]
            if len(instances) != 1:
                raise AccessCheckError("IBM did not list the designated USC instance for this account.")
            available = service.backends(instance=instance)
            matches = [b for b in available if b.name == BACKEND]
            if not matches:
                names = sorted(b.name for b in available if re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", b.name))
                raise AccessCheckError("Fez is unavailable on USC. Available backends: " + (", ".join(names) or "(none)"))
            target, = matches
            if target._instance != instance or service.active_instance() != instance or target.configuration().simulator:
                raise AccessCheckError("IBM did not return a physical Fez backend bound to the USC instance.")
            status = target.status()
            if not status.operational or status.status_msg.lower() != "active":
                raise AccessCheckError("USC can access Fez, but the device is currently unavailable for new jobs.")
            name = str(instances[0].get("name") or "")
            display = name if re.fullmatch(r"[\w .-]{1,48}", name) and not re.search(r"[\w-]{30}", name) else ""
    except AccessCheckError:
        raise
    except Exception as exc:
        # SDK error messages can contain request data. Only emit the exception type.
        message = f"USC Runtime access check failed ({type(exc).__name__})."
    finally:
        logging.disable(previous)
    if message:
        raise AccessCheckError(message)
    label = f" ({display})" if display else ""
    print(f"IBM verified the designated USC instance{label} and access to physical {target.name}.", flush=True)
    return service, target


if __name__ == "__main__":
    try:
        connect()
    except AccessCheckError as exc:
        raise SystemExit(str(exc)) from None
