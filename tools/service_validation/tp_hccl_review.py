"""Join the two A2 TP2 measurement traces to the originating CANN export.

This reader checks the single captured business step of each generation.
Connection IDs are database-local. The native symbol and wire format are
not present in these tables.
"""
from hashlib import sha256
import json
from pathlib import Path
import struct

from .dedicated_effects import Archive
from .tp_entry_review import check
from . import tp_profile_review, tp_local_review


# Key the record layouts by BOTH installed image and set of parser sources.
_PARSERS = {
    "sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7":
        "3affd3fcb313c7be2984ec8b4dea7c2af06f34b3f97fc3369677eebd680aa5b7",
    "sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1":
        "67aaba5a03b77ac760aa1503d88700c28c9aa204ea2d0efc66953bdeab9cf821",
}
_KIND = "hcom_allReduce_"


def digest(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def single(rows, name):
    check(len(rows) == 1, name)
    return rows[0]


def raw_capture(archive, row):
    root = row["files"]["root"]
    def read(k):
        data = archive.read("device/" + k)
        check(sha256(data).hexdigest() == archive.manifest[k], "RAW_HASH")
        return data

    def slices(leaf):
        stem = root + "host/data/" + leaf + ".slice_"
        keys = {int(k[len(stem):]): k for k in archive.manifest
                if k.startswith(stem) and k[len(stem):].isdigit()}
        check(keys and set(keys) == set(range(len(keys))), "RAW_SLICES")
        return [read(keys[i]) for i in range(len(keys))]

    def records(leaf, fmt):
        return list(struct.iter_unpack("<" + fmt, b"".join(slices(leaf))))

    names = {}
    for chunk in slices("unaging.additional.hash_dic"):
        for line in chunk.splitlines():
            key, value = line.split(b":", 1)
            check(names.setdefault(int(key), value.decode()) == value.decode(), "RAW_ID_COLLISION")
    info = archive.doc(root.split("PROF_")[0] + "profiler_info_" + str(row["rank"]))
    return dict(names=names, info=info, start=json.loads(read(root+"host/start_info")),
                end=json.loads(read(root+"host/end_info")),
                operations=records("aging.compact.hccl_op_info", "HHIIIQBBQQQ14x"),
                nodes=records("aging.compact.node_basic_info", "HHIIIQQIQIIQI"),
                tasks=records("unaging.additional.hccl_info", "HHIII4Q6IQ2Id3Q6I112x"))


def verify_clock(p, raw, ticks, op, api):
    info = raw["info"]
    start, end = info["start_info"], info["end_info"]
    check(start["syscnt_enable"] and start["freq"] > 0 and ticks >= start["start_cnt"],
          "RAW_FREQUENCY")
    # The CANN counter starts against MONOTONIC_RAW. Python records
    # MONOTONIC. Convert each independently to the host wall-clock domain.
    mono_raw = start["start_monotonic"] + (ticks-start["start_cnt"])*1000//start["freq"]
    offset = end["collectionTimeEnd"] - end["MonotonicTimeEnd"]
    begin, returned, synced = [p[k]+offset for k in ("begin_ns", "return_ns", "synchronized_ns")]
    check(all(type(x[key]) is int for x in (op, api) for key in ("startNs", "endNs"))
          and begin <= api["startNs"] < api["endNs"] <= returned
          and begin <= op["startNs"] < op["endNs"] <= returned <= synced, "HCCL_TIME")
    for anchor, key in [(raw["start"],"collectionTimeBegin"), (raw["end"],"collectionTimeEnd")]:
        stamp = int(anchor[key])*1000 + mono_raw - int(anchor["clockMonotonicRaw"])
        check(begin <= stamp <= returned, "RAW_CLOCK")
    return dict(before_return_ns=returned-op["endNs"], before_sync_ns=synced-op["endNs"],
                after_begin_ns=op["startNs"]-begin)


def verify(row, db, raw):
    p = row["profile"]
    rank = row["rank"]
    op, event = db["operation"], db["hccl"]
    api = single(db["api"], "LAUNCH_COUNT")
    group = single(db["participants"], "PARTICIPANT_COUNT")
    task = single(db["tasks"], "TIMED_TASK_COUNT")
    header = single(raw["operations"], "RAW_OP_COUNT")
    names = raw["names"]
    tid, tick = header[3], header[5]
    node = single([n for n in raw["nodes"] if (n[3], n[5]) == (tid, tick)], "RAW_NODE")
    comm = p["before"]["communication_group"]
    check(db["manifest"] == row["files"]["manifest"] and db["root"] == row["files"]["root"]
          and db["root"].startswith(f'tp-g{p["generation"]}-r{rank}/')
          and p["rank"] == raw["info"]["rank_id"] == rank and p["tp"] == [0,1]
          and p["device"] == f"npu:{rank}" and p["before"] == p["after"], "TRACE_OWNER")
    check(tuple(header[:3]) == (0x5a5a,10000,10) and tuple(node[:3]) == (0x5a5a,10000,0)
          and names[node[6]] == names[node[8]] == op["kind"] == event["op_name"] == event["op_type"] == _KIND
          and header[7] == op["dataType"] == 11 and op["dtype"] == event["data_type"] == "BFP16"
          and p["dtype"] == "torch.bfloat16" and event["task_type"] == "COMMUNICATION"
          and header[9] == op["count"] == event["count"] == p["elements"] > 0
          and op["retry"] == op["relay"] == event["retry"] == event["relay"] == 0, "HCCL_OP")
    check(names[header[8]] == event["alg_type"] == op["algorithm"]
          and names[header[10]] == comm == op["comm"]
          and str(header[10]) == event["group_name"] == group["group_name"]
          and group["rank_size"] == op["rankSize"] == len(p["tp"])
          and rank == group["local_rank"] == task["srcRank"]
          and rank == task["deviceId"] == group["device_id"] == event["device_id"] == op["deviceId"],
          "HCCL_GROUP")
    check(api["name"] == "launch" and (api["globalTid"] >> 32) == p["pid"] == task["globalPid"]
          and (api["globalTid"] & 0xffffffff) == tid == group["thread_id"] == event["thread_id"]
          and task["connectionId"] == group["op_id"] == api["connectionId"]
          == op["connectionId"] == event["connection_id"] and op["opId"] == task["opId"]
          and task["groupName"] == op["groupName"] and task["streamId"] == group["stream_id"]
          and task["taskId"] == group["task_id"] and task["startNs"] == op["startNs"]
          and task["endNs"] == op["endNs"] and 0 < task["valid"] == task["timed"] <= group["n"],
          "HCCL_JOIN")
    timing = verify_clock(p, raw, tick, op, api)
    contexts = raw["tasks"]
    check(len(contexts) == group["n"] and sorted(c[14] for c in contexts) == list(range(len(contexts)))
          and {c[10] for c in contexts} - {0xffffffff} == set(p["tp"])
          and all(tuple(c[:3]) == (0x5a5a,5500,0) and c[3] == tid and c[8] == header[10]
                  and c[9] == rank and c[11] == len(p["tp"]) and names[c[7]] == "AllReduce_"+comm
                  for c in contexts), "HCCL_CONTEXTS")
    size = op["count"]*2
    transfers = sorted((c for c in contexts if c[21] == size), key=lambda c:c[14])
    check(len(db["copies"]) == len(transfers) == 2 and transfers[0][19] == p["ptr"] == transfers[1][20]
          and p["ptr"] not in (transfers[0][20], transfers[1][19])
          and [c[14] for c in contexts if p["ptr"] in c[19:21]] == [c[14] for c in transfers],
          "HCCL_BUFFER")
    prev = op["startNs"]
    for c, timed in zip(transfers, db["copies"], strict=True):
        check(names[c[6]] == timed["name"] == "Memcpy" and c[14] == timed["contextId"]
              and c[9] == c[10] == timed["dstRank"] == rank and timed["size"] == size
              and all(timed[k] == task[k] for k in ("streamId","taskId","connectionId","opId",
                                                      "globalPid","srcRank","groupName"))
              and prev <= timed["startNs"] < timed["endNs"] <= op["endNs"], "HCCL_COPY")
        prev = timed["endNs"]
    return dict(generation=p["generation"], rank=rank, step=1, label=row["label"],
                request=row["request"], site=row["site"], send=row["sent"], result=row["returned"],
                group=comm, count=op["count"], dtype=op["dtype"], algorithm=op["algorithm"],
                both_buffer_copies_bytes=size, contexts=len(contexts), timed=task["timed"],
                measured_stream=task["streamId"], logical_stream=p["before"]["collective_stream_id"],
                timing=timing, manifest=db["manifest"])


def review(directory, receipt, db):
    profiles = tp_profile_review.review(directory, receipt)
    scale = tp_local_review.review(directory, receipt)
    check(db["archive"] == profiles["archive"] and db["image"] == receipt["image"]
          and _PARSERS.get(db["image"]) == digest(db["source"])
          and db["devices_used_for_export"] is False and db["qualification_granted"] is False
          and db["exporter"] == sha256(Path(__file__).with_name("tp_profile_export.py").read_bytes()).hexdigest(),
          "EXPORT_IDENTITY")
    rows = profiles["records"]
    check(len(db["records"]) == len(rows) == 4
          and {r["files"]["root"].split("/")[0] for r in rows} == set(db["records"]), "EXPORT_SET")
    archive = Archive(directory)
    try:
        check(archive.metadata["archive"] == db["archive"] == scale["archive"], "RAW_ARCHIVE")
        facts = [verify(r, db["records"][r["files"]["root"].split("/")[0]], raw_capture(archive,r))
                 for r in rows]
        for cycle in receipt["cycles"]:
            pair = [x for x in facts if x["generation"] == cycle["generation"]]
            check([x["rank"] for x in pair] == receipt["members"]
                  and all(pair[0][k] == pair[1][k] for k in ("label","request","site","count","result",
                                                            "group","dtype","algorithm"))
                  and pair[0]["result"] == cycle["sum"]["steps"][0]["received"], "HCCL_PEERS")
        return dict(**archive.metadata, records=facts, profile=digest(profiles), scale=digest(scale),
                    database_export=digest(db), measurement=digest(receipt),
                    reviewer=sha256(Path(__file__).read_bytes()).hexdigest(),
                    coverage="first business sum per rank and generation only",
                    actual_symbol_proven=False, native_variant=False, network_int8_proven=False,
                    stream_id_mapping_proven=False, qualification_granted=False)
    finally:
        archive.file.close()
