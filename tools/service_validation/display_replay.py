"""Replay installed display logic on sealed, audited projection receipts.

No service calls and no permission decisions. The original API completion
counter, when absent, must stay unknown even if other files list requests.
"""
import hashlib
import json
import re
import tarfile
from pathlib import Path
from types import SimpleNamespace


def check(condition, code):
    if not condition:
        raise ValueError(code)


def receipts(path, expected):
    with path.open("rb") as stream:
        check(hashlib.file_digest(stream, "sha256").hexdigest() == expected, "ARCHIVE")
        stream.seek(0)
        raw = {}
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                if re.fullmatch(r"device/(?:files|(?:dcat|cfe)-[\w.-]+-(?:show|query-\d+))\.json", member.name):
                    check(member.isfile() and member.name not in raw, "RECEIPT")
                    raw[member.name] = tar.extractfile(member).read()
    hashes = json.loads(raw.pop("device/files.json"))
    for name, data in raw.items():
        check(hashes[name[7:]] == hashlib.sha256(data).hexdigest(), name)
    return {name[7:-5]: json.loads(data) for name, data in raw.items()}


def replay(pair, entry, records):
    from dcatpfi_tools.b3_cli import render
    from dcatpfi_tools.service_control import Controller

    recipe = pair["contract"]
    public = recipe["public"]
    label = ("dcat" if entry["program"] == "dcat" else "cfe") + "-" + public.split(".")[-1]
    show = records[label + "-show"]
    check(show["public_name"] == public and list(show["sites"]) == [recipe["name"]], label)
    site = show["sites"][recipe["name"]]
    original = [len(r["value"]["targets"]) for r in show["ranks"]]
    rows = []
    for worker, old in zip(show["identity"], show["ranks"], strict=True):
        check(worker["rank"] == old["rank"], "SUBJECT")
        # Retain the archived environment. Replaying presentation grants no
        # new installation permission and does not refresh an expired lease.
        ctx = SimpleNamespace(environment=lambda *args: old["value"]["environment"])
        metadata = Controller.metadata(ctx, worker, recipe["name"], site)
        rows.append(dict(old, value=metadata))
    location = render(SimpleNamespace(verb="show", name=public), dict(show, ranks=rows))[2]
    paths = [[t["name"] for t in r["value"]["targets"]] for r in rows]
    same = bool(paths[0]) and all(sorted(v) == sorted(paths[0]) for v in paths)
    if same:
        check(location.endswith(f"{len(paths[0])} 个位置"), location)
    else:
        check("未核实" in location or "不同" in location, location)

    keys = {int(k.rsplit("-", 1)[1]): k for k in records if k.startswith(label + "-query-")}
    check(keys and sorted(keys) == list(range(len(keys))), label + " QUERIES")
    for wave in range(len(keys)):
        result = records[keys[wave]]
        check(result["identity"] == show["identity"] and result["public_name"] == public, "IDENTITY")
        lines = render(SimpleNamespace(verb="query", name=public), result)
        check(len(lines) >= len(rows) + 2, "RANK_LINES")
        totals = []
        for i, (rank, current) in enumerate(zip(rows, result["ranks"], strict=True)):
            report = current["value"]["report"]
            a = report["attempts"]
            totals.append(a["consumed"])
            check(rank["rank"] == current["rank"] and
                  lines[i + 2] == f"rank {rank['rank']}  调度帧 {report['steps']}，命中 {a['hits']}，消费 {a['consumed']}，失败 {a['failed']}",
                  keys[wave] + " COUNTERS")
        if any(i.get("plugin") is False for i in result["identity"]) and not all(
                x["value"].get("request_count_source") == "api_completed_since_enable" for x in result["ranks"]):
            check(lines[1].endswith("未记录"), "UNKNOWN_REQUESTS")
    check(totals == entry["consumed"], label + " FINAL")
    return dict(entry=entry["program"], public=public, queries=len(keys),
                workers=len(rows), original_targets=original, display=location, count=len(paths[0]) if same else None,
                final_consumed=totals, completed=lines[1].split()[-1])


def audit(coverage, root):
    windows = []
    for w in coverage["windows"]:
        name = w["source"].removesuffix("-review.json")
        check(re.fullmatch(r"[qv]prod[0-9]+[a-z]*", name), name)
        items = receipts(Path(root) / ("dcat-blue-1215-service-" + name) / "evidence.tar.gz", w["archive_sha"])
        cycles = [replay(p, entry, items) for p in w["pairs"] for entry in p["entries"]]
        check(len(cycles) == len(w["pairs"]) * 2, "REUSE")
        windows.append(dict(source=name, archive_sha=w["archive_sha"], cycles=cycles))
    all_cycles = [r for w in windows for r in w["cycles"]]
    return dict(windows=windows, shows=len(all_cycles), queries=sum(r["queries"] for r in all_cycles),
                rank_lines=sum(r["queries"]*r["workers"] for r in all_cycles),
                unresolved=sum(r["count"] is None for r in all_cycles),
                unknown_completion=sum(r["completed"]=="未记录" for r in all_cycles),
                mode="offline_display_only", devices_used=False, qualification_granted=False)
