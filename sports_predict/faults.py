"""Named failure points used by tests to kill or pause a process at exact steps.

Production never sets FAULT_ENV, so every call is a no-op. A test starts a child
process with ``SPORTS_FAULT_POINT=<point>`` (kill, the default) or
``SPORTS_FAULT_POINT=<point>:pause=<seconds>``; the child then exits with
``os._exit`` or sleeps when it reaches that point.
"""

import os
import time

FAULT_ENV = "SPORTS_FAULT_POINT"
KILL_EXIT_CODE = 86

POINTS = (
    "import.before_commit",
    "import.after_commit",
    "train.after_temp_write",
    "train.after_fsync",
    "train.after_rename",
    "train.before_commit",
    "train.after_commit",
)


def hit(point):
    spec = os.environ.get(FAULT_ENV)
    if not spec:
        return
    name, _, action = spec.partition(":")
    if name != point:
        return
    if action.startswith("pause="):
        time.sleep(float(action[len("pause="):]))
        return
    os._exit(KILL_EXIT_CODE)
