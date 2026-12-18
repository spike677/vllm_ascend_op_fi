"""Check installed Ascend profiler interfaces off-device. No runtime evidence."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def surface(pin):
    if list(Path('/dev').glob('davinci*')):
        raise RuntimeError('DEVICE_MAPPED')
    base = Path(pin['cann'])
    dist = importlib.metadata.distribution('torch_npu')
    if dist.version != pin['torch_npu'] or not all(
            sha(base/'include'/k) == h for k, h in pin['headers'].items()):
        raise RuntimeError('TARGET')
    import torch_npu
    backend = torch_npu._C._distributed_c10d.ProcessGroupHCCL
    methods = {m: (getattr(backend, m).__doc__ or '').splitlines()[:2]
               for m in ('get_coll_stream_id', 'get_hccl_comm_name', '_get_stream_id')
               if callable(getattr(backend, m, None))}
    provider = dist.locate_file('torch_npu/profiler/profiler_interface.py')
    directory = base/'tools/profiler/profiler_tool/analysis'
    db = directory/'common_func/db_name_constant.py'
    hccl = directory/'msmodel/hccl/hccl_model.py'
    task = directory/'mscalculate/hccl/hccl_task.py'
    header = base/'include/acl/acl_prof.h'

    def selected(file, terms):
        if not file.is_file():
            return []
        return [[i, line.strip()] for i, line in enumerate(file.read_text().splitlines(), 1)
                if any(t in line for t in terms)]

    return dict(schema=1, cann=str(base), torch_npu=dist.version, methods=methods,
                sources={str(f): sha(f) for f in (provider, header, hccl, db, task)
                         if f.is_file()},
                profiler=selected(provider, ('get_hccl_comm_name(', 'init_comm=False')),
                flags=selected(header, ('#define ACL_PROF_HCCL_TRACE', '#define ACL_PROF_ACL_API')),
                table_names=selected(db, ('DB_HCCL =', 'TABLE_HCCL_OP =', 'TABLE_HCCL_TASK =')),
                fields=selected(hccl, ('op_name, task_type, op_type, connection_id',
                                       'data_type, alg_type, count, group_name,',
                                       'stream_id as stream_id, a.task_id')),
                devices_used=False, group_created=False, actual_call=False,
                qualification_granted=False)


if __name__ == '__main__':
    print('SURFACE ' + json.dumps(surface(json.load(sys.stdin)), sort_keys=True))
