"""S1 imports/registrations and S2 postwrite build in a no-device container.

Each check retains failures independently. A successful postwrite build never
qualifies other Native libraries or any hardware/model combination.
"""
import ctypes
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def child(kind, output):
    record=dict(check=kind,status='FAILED',devices_used=False)
    try:
        if kind=='plugins':
            from vllm.plugins import load_general_plugins
            entries=[dict(group=e.group,name=e.name,value=e.value)
                     for group in ('vllm.general_plugins','vllm.platform_plugins')
                     for e in importlib.metadata.entry_points(group=group)]
            record['entries']=entries
            load_general_plugins()
            from vllm.model_executor.models import ModelRegistry
            record['architectures']=sorted(ModelRegistry.get_supported_archs())
            record['loaded_modules']={name:dict(path=m.__file__,sha256=digest(m.__file__))
                for name,m in sorted(sys.modules.copy().items())
                if (name.startswith(('vllm_ascend','ms_service_profiler','arctic_inference'))
                    and getattr(m,'__file__',None) and Path(m.__file__).is_file())}
        else:
            module=importlib.import_module(kind)
            record.update(path=module.__file__,sha256=digest(module.__file__),
                          version=str(getattr(module,'__version__','not exported')))
        record['status']='PASSED'
    except BaseException as error:
        record.update(error=repr(error),traceback=traceback.format_exc())
    Path(output).write_text(json.dumps(record,indent=2)+'\n')
    return int(record['status']!='PASSED')


def run(output, source):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    result=dict(schema='dcat.framework-no-device.v1',devices_used=False,
                s1={},s2={},qualification_granted=False,
                environment={k:os.environ.get(k) for k in
                  ('PYTHONPATH','LD_LIBRARY_PATH','VLLM_PLUGINS','TORCH_DEVICE_BACKEND_AUTOLOAD')})
    for name in ('torch','torch_npu','transformers','vllm','vllm_ascend','plugins'):
        record=out/(name+'.json');start=time.monotonic()
        with (out/(name+'.log')).open('wb') as log:
            try:
                proc=subprocess.run([sys.executable,'-B','-P',__file__,'child',name,str(record)],
                    stdout=log,stderr=log,timeout=90)
                code=proc.returncode
            except subprocess.TimeoutExpired:
                code=124
        row=json.loads(record.read_bytes()) if record.exists() else dict(status='FAILED',error='TIMEOUT_OR_CHILD_EXIT')
        row.update(exit_code=code,elapsed_seconds=time.monotonic()-start)
        record.write_text(json.dumps(row,indent=2)+'\n')
        result['s1'][name]=dict(status=row['status'],exit_code=code,file=record.name,sha256=digest(record))
    try:
        from build_native_regions import build
        candidates=[Path(p) for p in ('/usr/local/Ascend/ascend-toolkit/latest','/usr/local/Ascend/cann/latest')]
        candidates+=sorted(Path('/usr/local/Ascend').glob('cann-*'))
        sdk=next(p.resolve() for p in candidates if (p/'include/acl/acl.h').is_file())
        build(source,sdk,out/'postwrite')
        lib=out/'postwrite/libdcat_postwrite.so'
        loaded=ctypes.CDLL(str(lib))
        symbols=('dcat_pw_open_stream_v2','dcat_pw_copy_region_v2','dcat_pw_restore','dcat_pw_release')
        for symbol in symbols:getattr(loaded,symbol)
        result['s2']=dict(status='PASSED',scope='postwrite only',sdk=str(sdk),
                          library_sha256=digest(lib),symbols=list(symbols),npu_calls=0)
    except BaseException as error:
        result['s2']=dict(status='FAILED',scope='postwrite only',error=repr(error),traceback=traceback.format_exc())
    result['status']='PASSED' if all(v['status']=='PASSED' for v in result['s1'].values()) and result['s2']['status']=='PASSED' else 'PARTIAL'
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    (out/'SHA256SUMS.json').write_text(json.dumps({str(p.relative_to(out)):digest(p)
        for p in out.rglob('*') if p.is_file() and p.name!='SHA256SUMS.json'},indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    if sys.argv[1]=='child':sys.exit(child(*sys.argv[2:]))
    run(*sys.argv[2:])
