"""Read-only input, offline Ascend msprof export for a dedicated TP2 trace.

Run in the originating image without devices. Mount the four generation/rank
folders under /raw read-only, with private writable /tmp. Retain the input
hash and the original communication and task connection identifiers.
"""
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import shutil


def check(ok, code):
    if not ok:
        raise ValueError('OFFLINE_PROF_' + code)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def rows(db,query):
    return [dict(r) for r in db.execute(query)]


def snapshot(work):
    filename,=work.rglob('msprof_*.db')
    db=sqlite3.connect(filename.as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    try:
        op,=rows(db,"""SELECT o.*, g.value AS comm, v.value AS kind,
                    a.value AS algorithm, dt.name AS dtype, k.value AS event
                    FROM COMMUNICATION_OP o
                    JOIN STRING_IDS g ON g.id=o.groupName
                    JOIN STRING_IDS v ON v.id=o.opType
                    JOIN STRING_IDS a ON a.id=o.algType
                    JOIN STRING_IDS k ON k.id=o.opName
                    JOIN ENUM_HCCL_DATA_TYPE dt ON dt.id=o.dataType""")
        check(rows(db,'SELECT count(*) AS n FROM COMMUNICATION_OP')==[{'n':1}], 'OP_COUNT')
        api=rows(db,"""SELECT c.startNs,c.endNs,c.globalTid,c.connectionId,v.value AS name
                     FROM CANN_API c JOIN STRING_IDS v ON v.id=c.name
                     JOIN COMMUNICATION_OP o ON c.connectionId=o.connectionId""")
        tasks=rows(db,"""SELECT t.streamId,t.taskId,t.globalPid,t.connectionId,t.deviceId,
                       c.groupName,c.opId,c.srcRank,count(*) AS timed,
                       min(t.startNs) AS startNs,max(t.endNs) AS endNs,
                       sum(t.startNs>0 AND t.endNs>=t.startNs) AS valid
                       FROM COMMUNICATION_TASK_INFO c JOIN TASK t ON c.globalTaskId=t.globalTaskId
                       GROUP BY t.streamId,t.taskId,t.globalPid,t.connectionId,t.deviceId,
                                c.groupName,c.opId,c.srcRank""")
        copies=rows(db,"""SELECT t.streamId,t.taskId,t.globalPid,t.connectionId,t.contextId,
                        t.startNs,t.endNs,c.size,c.srcRank,c.dstRank,c.opId,c.groupName,v.value AS name
                        FROM COMMUNICATION_TASK_INFO c JOIN TASK t ON c.globalTaskId=t.globalTaskId
                        JOIN STRING_IDS v ON v.id=c.name JOIN COMMUNICATION_OP o ON c.opId=o.opId
                        WHERE c.size=2*o.count ORDER BY t.contextId""")
        rank_map=rows(db,'SELECT * FROM RANK_DEVICE_MAP')
    finally:
        db.close()
    local,=work.rglob('hccl.db')
    db=sqlite3.connect(local.as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    try:
        hccl,=rows(db,'SELECT * FROM HCCLOP')
        participants=rows(db,"""SELECT stream_id,task_id,device_id,local_rank,rank_size,op_id,
                             group_name,thread_id,count(*) AS n FROM HCCLTask
                             GROUP BY stream_id,task_id,device_id,local_rank,rank_size,op_id,group_name,thread_id""")
    finally:
        db.close()
    return dict(operation=op,api=api,tasks=tasks,copies=copies,hccl=hccl,
                participants=participants,rank_map=rank_map)


def export(source, ms):
    check(not source.is_symlink() and source.is_dir(), 'DIRECTORY')
    hashes={}
    for path in sorted(source.rglob('*')):
        check(not path.is_symlink(), 'LINK')
        if path.is_file():
            hashes[str(path.relative_to(source.parent))]=sha(path)
    src,=source.glob('*/PROF_*')
    with TemporaryDirectory(dir='/tmp') as tmp:
        work=Path(tmp)/src.name
        shutil.copytree(src,work)
        proc=subprocess.run([sys.executable,str(ms),'export','db','--collection-dir',str(work)],
                            text=True,capture_output=True,timeout=80,check=False)
        check(proc.returncode==0, 'EXPORT')
        data=snapshot(work)
    data.update(root=str(src.relative_to(source.parent))+'/',
                manifest=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest())
    return data


def run():
    check(not list(Path('/dev').glob('davinci*')),'DEVICES')
    check(shutil.disk_usage('/tmp').free>=256*1024**2,'SPACE')
    root=Path('/usr/local/Ascend/ascend-toolkit/latest/tools/profiler/profiler_tool/analysis').resolve()
    ms=root/'msprof/msprof.py'
    files=[ms,root/'msinterface/msprof_entrance.py',root/'msparser/data_struct_size_constant.py',
           root/'msparser/compact_info/hccl_op_info_bean.py',root/'msparser/compact_info/node_basic_info_bean.py',
           root/'msparser/add_info/hccl_info_bean.py',root/'msparser/compact_info/task_track_bean.py']
    parser={str(p):sha(p) for p in files}
    records={}
    for generation in (1,2):
        for rank in (0,1):
            label='tp-g%d-r%d'%(generation,rank)
            records[label]=export(Path('/raw')/label,ms)
    return dict(source=parser,records=records,devices_used_for_export=False,qualification_granted=False)


if __name__=='__main__':
    print('HCCL38 '+json.dumps(run(),separators=(',',':'),sort_keys=True,allow_nan=False))
