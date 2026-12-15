"""Bind prior *calculation* observations to a reviewed pair of installed artifacts."""
from zipfile import ZipFile
from q4_preflight19 import sha, read, check

PREVIOUS='3d0c44bce173a7058759d73f1f423336029abf33bb121e7c339edadd28c289b9'
NATIVE='7927a37d70666073fee89c797bf868ca55aa2eb0310f60b937d0495b5067ae32'
REVIEW={
    'dcatpfi_tools/b3_cli.py':'命令转到独立控制通道',
    'dcatpfi_tools/b3_registry.py':'registry 选择同一通道',
    'dcatpfi_tools/service_api.py':'业务准入与中间件衔接',
    'dcatpfi_tools/service_engine.py':'增加 identity 查询，原切换动作未变',
    'dcatpfi_tools/service_entry.py':'根据启用配置选择命令入口',
    'dcatpfi_tools/service_native.py':'新增插件与原生应用生命期',
    'dcatpfi_tools/service_socket.py':'新增本地服务控制通道',
    'fault_injection/b3/service_worker.py':'初始化核实插件，回执加 plugin 和 measure。绑定、量化配对、恢复代码不变',
}


def contents(folder,expected):
    build=read(folder/'build.json')
    file=folder/build['wheel']
    check(sha(file.read_bytes())==build['sha256']==expected,'UNREVIEWED_SOURCE_PAIR')
    with ZipFile(file) as z:
        files={p:sha(z.read(p)) for p in z.namelist() if p.endswith('.py')}
    return build,files


def pair(previous,native):
    source,left=contents(previous,PREVIOUS)
    target,right=contents(native,NATIVE)
    delta={p for p in set(left)|set(right) if left.get(p)!=right.get(p)}
    check(delta==set(REVIEW),'REUSE_REVIEW')
    return dict(before=source['sha256'],after=target['sha256'],
                changed={p:dict(before=left.get(p),after=right[p],reason=REVIEW[p]) for p in sorted(delta)},
                identical={p:left[p] for p in sorted(left) if p not in delta},
                scope='原语、参数、消费和改写关系的专项测量。真实入口、服务切换和恢复按新制品逐项复验。')


def can_correlate(measured,current):
    keys=('row','primitive','public','semantic','adapter','site','consumer','image','profiles','model_identity')
    return any(a['model_identity'] and all(a[k]==b[k] for k in keys)
               and a['passed'] and a['audit'] and a['recovered'] and (not a['native_serve'] or a.get('measured_native'))
               and b['passed'] and b['audit'] and b['recovered'] and b['native_serve'] and not b.get('measured_native') and b['mode']=='dcat'
               and all(r['metrics'] for r in a['ranks'])
               for a in measured['evidence'] for b in current['evidence'])
