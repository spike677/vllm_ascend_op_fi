"""Construct a complete small trace and change one link at a time."""
from copy import deepcopy
import unittest

from tools.service_validation.tp_hccl_review import verify


def trace():
    channel = dict(communication_group="group", collective_stream_id=43)
    p = dict(rank=0, pid=7, generation=2, ptr=800, tp=[0, 1], dtype="torch.bfloat16",
             device="npu:0", elements=10, before=channel, after=channel,
             begin_ns=10, return_ns=400, synchronized_ns=420)
    files = dict(root="tp-g2-r0/profile/", manifest="manifest")
    row = dict(profile=p, rank=0, files=files, request="req", site="o_proj",
               label="cfe-entry", sent="sent", returned="received")
    api = dict(name="launch", globalTid=(7 << 32)+8, connectionId=31, startNs=1100, endNs=1290)
    op = dict(kind="hcom_allReduce_", dataType=11, dtype="BFP16", count=10, retry=0, relay=0,
              algorithm="Ring", comm="group", groupName=4, rankSize=2, deviceId=0,
              connectionId=31, opId=0, startNs=1210, endNs=1330)
    hccl = dict(op_name=op["kind"], op_type=op["kind"], data_type="BFP16", count=10,
                retry=0, relay=0, task_type="COMMUNICATION", alg_type="Ring", group_name="55",
                device_id=0, thread_id=8, connection_id=31)
    group = dict(group_name="55", device_id=0, local_rank=0, rank_size=2,
                 thread_id=8, stream_id=12, op_id=31, task_id=9, n=3)
    task = dict(srcRank=0, deviceId=0, globalPid=7, connectionId=31, opId=0, groupName=4,
                taskId=9, streamId=12, startNs=1210, endNs=1330, valid=3, timed=3)
    copies = [dict(task, name="Memcpy", dstRank=0, contextId=i, size=20, startNs=1220+i*30,
                   endNs=1240+i*30) for i in (0, 2)]
    db = dict(**files, api=[api], operation=op, hccl=hccl, participants=[group],
              tasks=[task], copies=copies)
    contexts = []
    for i, (src, dst) in enumerate([(800, 900), (900, 1000), (1000, 800)]):
        c = [0]*28
        c[:12] = [0x5a5a, 5500, 0, 8, 0, 100, 56, 59, 55, 0, int(i == 1), 2]
        c[14] = i
        c[19:22] = [src, dst, 10 if i == 1 else 20]
        contexts.append(c)
    raw = dict(names={55:"group", 56:"Memcpy", 57:"Ring", 58:op["kind"], 59:"AllReduce_group"},
               nodes=[[0x5a5a,10000,0,8,0,100,58,0,58]],
               operations=[[0x5a5a,10000,10,8,0,100,0,11,57,10,55]],
               tasks=contexts, info=dict(rank_id=0,
                   start_info=dict(syscnt_enable=True, freq=100, start_cnt=80, start_monotonic=0),
                   end_info=dict(collectionTimeEnd=1600, MonotonicTimeEnd=600)),
               start=dict(clockMonotonicRaw="0", collectionTimeBegin="1"),
               end=dict(clockMonotonicRaw="1000", collectionTimeEnd="2"))
    return row, db, raw


class HcclJoin(unittest.TestCase):
    def test_independent_stream_domains(self):
        result = verify(*trace())
        self.assertEqual((result["measured_stream"],result["logical_stream"]), (12,43))
        self.assertEqual(result["timing"]["before_return_ns"], 70)

    def test_counterexamples(self):
        changes = [
            ("TRACE_OWNER", (0, "profile", "generation"), 1),
            ("TRACE_OWNER", (1, "manifest"), "borrowed"),
            ("PARTICIPANT_COUNT", (1, "participants"), []),
            ("HCCL_GROUP", (1, "participants", 0, "local_rank"), 1),
            ("HCCL_JOIN", (1, "api", 0, "connectionId"), 44),
            ("HCCL_JOIN", (1, "tasks", 0, "streamId"), 43),
            ("HCCL_JOIN", (1, "tasks", 0, "globalPid"), 11),
            ("HCCL_TIME", (0, "profile", "return_ns"), 329),
            ("RAW_CLOCK", (2, "end", "collectionTimeEnd"), "3"),
            ("HCCL_OP", (2, "operations", 0, 7), 2),
            ("HCCL_OP", (2, "operations", 0, 9), 20),
            ("HCCL_BUFFER", (2, "tasks", 0, 19), 799),
            ("HCCL_BUFFER", (2, "tasks", 2, 20), 801),
            ("HCCL_CONTEXTS", (2, "tasks", 1, 10), 0),
            ("HCCL_CONTEXTS", (2, "tasks", 1, 8), 54),
            ("HCCL_COPY", (1, "copies", 1, "contextId"), 1),
            ("HCCL_COPY", (1, "copies", 1, "size"), 10),
        ]
        for code, path, value in changes:
            with self.subTest(path=path):
                args = trace()
                obj = args
                for k in path[:-1]:
                    obj = obj[k]
                obj[path[-1]] = value
                with self.assertRaisesRegex(ValueError, code):
                    verify(*args)

    def test_no_duplicate_calls(self):
        row, db, raw = trace()
        raw["operations"].append(deepcopy(raw["operations"][0]))
        with self.assertRaisesRegex(ValueError, "RAW_OP_COUNT"):
            verify(row, db, raw)
