"""Reproducible literal and deployment constraint review for the installed service path."""
from pathlib import Path
import ast
import re
import sys
from zipfile import ZipFile

from q4_preflight19 import O, D, read, sha, check

KEYS=re.compile(r'layer|hidden|ratio|index_source|head|projection|tp2|profile|shape|dtype|stride|npu_format|format |'
                r'width|group|rank|world|tp\b|\bep|capacity|version|eager|async_scheduling|timeout|'
                r'prefix|prompt|request|gain|mode|requant|clamp|quant|runner|token|batch|scale|size|\bport\b',re.I)
TARGETS=('fault_injection/b3/service_', 'fault_injection/b3/quant_squeeze',
         'fault_injection/b3/readonly_v', 'fault_injection/b3/primitives.py',
         'dcatpfi_tools/service_', 'dcatpfi_tools/b3_host_entry.py')
TESTS=('service_probe20.py','service_window20.py','service_executor20.py','service_window_controller.py')


def classify(path,line):
    if path.startswith('tools/'):
        return '测试参数','只影响蓝区验证驱动'
    if path.endswith(('service_profiles.py','b3_host_entry.py')):
        return '模型或部署','适配档案或冻结旧启动器，未授权的运行组合保持关闭'
    if path.endswith('service_catalogue.py') or (path.endswith(('service_projection.py','quant_squeeze.py',
            'primitives.py')) and re.search(r'gain|clamp|floor|\b96\b|\b256\b|\b64\b|shared_int8|requant',line)):
        return '故障语义','按变体、强度和语义版本检查，改变需重测'
    if re.search(r'dtype|device|alias|storage|stride|format|contiguous|int8|float|weight|shape|layout|'
                 r'numel|ndim|dim\(|pin|\bspans?\b|npu_|\[.*\]|1 <<',line):
        return '算子约束','检查实际存储、形状、索引及资源边界'
    return '模型或部署','核查服务边界、组成员、框架分派和容量'


def audit(folder):
    build=read(folder/'build.json')
    path=folder/build['wheel']
    check(sha(path.read_bytes())==build['sha256'],'WHEEL')
    with ZipFile(path) as z:
        files={p:z.read(p) for p in z.namelist() if p.startswith(TARGETS) and p.endswith('.py')}
    for p in TESTS:
        files['tools/weekend_lab/'+p]=(D/p).read_bytes()
    result=['path\tsha256\tline\tkind\treview\ttext']
    for p,raw in sorted(files.items()):
        lines=raw.decode().splitlines()
        tree=ast.parse(raw)
        sites=set()
        for x in ast.walk(tree):
            if not isinstance(x,ast.Constant) or type(x.value) not in (str,int,float):
                continue
            if isinstance(x.value,str) and (len(x.value)>112 or x.value.startswith(('D032_', 'QMM_', 'SERVICE_'))):
                continue
            line=lines[x.lineno-1].strip().replace('\t',' ')
            if KEYS.search(line) or type(x.value) in (int,float) and abs(x.value)>2:
                sites.add((x.lineno,line))
        for n,line in sorted(sites):
            result.append('\t'.join((p,sha(raw),str(n),*classify(p,line),line)))
    (O/'service20/constraints.tsv').write_bytes(('\n'.join(result)+'\n').encode())
    print(len(files),len(result)-1)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
