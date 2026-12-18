"""Compare shutdown warnings with unmodified controls, without inferring ownership."""
import json
import re
from hashlib import sha256
from pathlib import Path

from .dedicated_effects import Archive
from .tp_entry_review import check


def review(directory):
    a = Archive(directory)
    try:
        release = a.doc("release")
        state = a.doc("state")
        guard = [json.loads(s) for s in a.read("bounded.jsonl").splitlines()]
        log = a.read("device/trial.log")
        check(state["phase"] == "FINISHED" and release["exit"] == 0 and release["removed"] is True,
              "SHUTDOWN")
        check(guard[-1]["phase"] == "guard_ended" and not any("check_error" in r for r in guard),
              "GUARD")
        check(sha256(log).hexdigest() == a.manifest["trial.log"], "TRIAL_LOG")
        counts = [int(n) for n in re.findall(rb"(\d+) leaked shared_memory objects to clean up", log)]
        check(len(counts) == log.count(b"leaked shared_memory"), "SHM_FORMAT")
        return dict(**a.metadata, log=a.manifest["trial.log"], exit=release["exit"],
                    removed=release["removed"], guard=guard[-1]["phase"], shm_warnings=counts,
                    stop_warnings=log.count(b"Stop profiler while current state is RECORD"),
                    per_object_release_proven=False, reviewer=sha256(Path(__file__).read_bytes()).hexdigest())
    finally:
        a.file.close()
