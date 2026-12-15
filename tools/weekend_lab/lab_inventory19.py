"""Inventory a fixed Git tree and compare actual shipped Python bytes without importing them."""
import ast
from collections import Counter, defaultdict
from pathlib import Path
from io import BytesIO
import tarfile

from field_baseline19 import DEST, COMMIT, git, read, pack, sha, check

TREE='6d8e5d9c4e465d92ed88de325aa184e270b6da76'
PREFIX='tools/weekend_lab/'
REWRITE={'adapt_q18','pack18','pack_pair17','pack_qplus17','pack_field17','pack_ds17'}
PRIMITIVE={'address_ranges','buffer17','layout17','nz17','quant17','qround17','routing_probe','more_probe','projection_probe'}
ROUTES={'control_grid_cpu','sitefacts18','routes18','q4_field17','q4_worker17','position_worker','trial_worker41',
        'pair_worker17','pair_protocol17','entry_1214','capability_1214','lab_registry','field_check17',
        'component_worker','component_1214','lab_sampler','target_check18','q4_preflight','q4_preflight19'}
CATEGORIES={'适配':'按角色与张量契约划分模型、框架适配，独立于执行入口',
            '构建':'只允许组合清单、配置与制品，不允许生成或重写执行源码',
            '试验':'保留为开发用例，不能作为产品运行时依赖',
            '验证':'保留请求、取证及断言，调用已安装原语和公共生命周期',
            '原语候选':'逐算子迁移到既有 fault_injection 实现，复用前核对读写和消费者',
            '只读与控制':'实际发现、准入、权限与状态分别核对',
            '审查':'离线保留证据与回放入口',
            '蓝区调度':'只在蓝区使用，不分发到服务端',
            '测试':'开发回归用，不放入服务进程'}

def group(n):
    k=Path(n).stem
    if k.startswith('test_') or k in {'cpu18','control_grid_cpu'}:return '测试'
    if k in REWRITE or k.startswith(('build_','bundle','pack','release','import','adapt_','prepare','source18','v41_micro','v1_install')):return '构建'
    if k in PRIMITIVE:return '原语候选'
    if k in ROUTES or k.startswith(('discover','survey','profile_','match','site','field_check','role_')):return '只读与控制'
    if k.startswith(('review','results','rc1','receipts','check','score','matrix','verify','compare','replay','mechanism','axes','active',
                      'crosscheck','coverage','deployment','field_baseline','forecast','freeze','ledger','history','latency','metrics','legacy',
                      'noise','position_facts','post2_delta','target_review','abi','q4_compare','q4_archive','q4_capture','q4_schemas')):return '审查'
    if k.startswith(('blue_','run_window','retire','resume','archive','process','image','pull','q4_load','q4_ranged','q4_image','q4_service',
                     'q4_start','live','sequential','activation_retry','router_retry','glm_rebuild','new_image_rebuild')):return '蓝区调度'
    if k.startswith(('q4_driver','qchecks','validate','roundtrip','join','trial','position','entry','cross','v1_rep','v4_hardware')):return '验证'
    if k.startswith(('q','ds_','index_target','fi','family','extra','quant','projection','routing','v4_')) and not k.endswith('_1214'):return '适配'
    return '试验'

def location(node):
    if isinstance(node,ast.Call):
        fn=ast.unparse(node.func)
        m=fn.split('.')[-1]
        if m in {'split','rsplit','replace','getsource','exec','compile','ZipFile','writestr','write_bytes','read_bytes'}:
            return m
    if isinstance(node,ast.Subscript) and isinstance(node.slice,ast.Slice):return 'slice'

def review():
    tar=git('archive','--format=tar',TREE,PREFIX)
    content={}
    with tarfile.open(fileobj=BytesIO(tar)) as t:
        for item in t:
            if item.isfile():
                name=item.name.removeprefix(PREFIX)
                check(name not in content and item.name.startswith(PREFIX),'SCOPE')
                content[name]=t.extractfile(item).read()
    summary={}
    for name,raw in sorted(content.items()):
        sites=defaultdict(list)
        if name.endswith('.py'):
            for n in ast.walk(ast.parse(raw,filename=name)):
                kind=location(n)
                if kind:sites[kind].append(n.lineno)
        summary[name]=dict(sha256=sha(raw),category=group(name),known_generation_path=Path(name).stem in REWRITE,
                     review_lines={k:sorted(set(l)) for k,l in sites.items()})
    def deployed(m):
        spec=read(DEST/(m+'-baseline.json'))
        check(spec['commit']==COMMIT,'TAG')
        by_name={}
        for path,h in spec['files'].items():
            if not path.endswith('.py'):continue
            base=Path(path).name
            source=summary.get(base)
            match='absent' if not source else ('identical' if h==source['sha256'] else 'different')
            by_name[path]=dict(shipped_sha256=h,matching_basename=match,
               identical_files=[k for k,v in summary.items() if v['sha256']==h],
               source_sha256=source and source['sha256'])
        return dict(archive=spec['sha256'],entries=by_name,counts=dict(Counter(v['matching_basename'] for v in by_name.values())))
    packages={m:deployed(m) for m in ('q4','v41')}
    record=dict(tree=TREE,prefix=PREFIX,files=summary,roles=CATEGORIES,
        counts=dict(Counter(r['category'] for r in summary.values())),archives=packages)
    check(len(summary)==sum(record['counts'].values()),'COUNT')
    (DEST/'lab-inventory.json').write_bytes(pack(record))
    return record

if __name__=='__main__':
    r=review()
    print(len(r['files']),r['counts'],{k:v['counts'] for k,v in r['archives'].items()})
