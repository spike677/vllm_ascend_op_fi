"""Cross-check PC-verified archive bytes against the released Q4 kit. No inference."""
from collections import Counter
from pathlib import Path
import ast
import hashlib
import json
import tarfile
import zipfile

from q4_preflight19 import D, O, CONFIG, KIT, check, read, sha
from q4_archive19 import folder, digest

R=O/'review19'
A='vllm_ascend/'
Q=A+'models/qwen4_exp/'
HARD=A+'device/hardware_profile.py'
CAP=Q+'capabilities.py'
QSA=Q+'qsa.py'
REVIEWED_QSA=('41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f',
              '7a442219c595c78d552626403cfa562022c88043d96d4d883a49116d0719476e')
W4=A+'quantization/methods/w4a8/w4a8.py'
MOE=A+'ascend_forward_context.py'
LEGACY=O/'review18'
BATCH={2,9,10,11,20,21,31,37}
NORM={6,18,22,30}
CACHED={14,26,28,40}
DIRECT={12,15,16,17,19,23,32,39}

def pack(data):
    return (json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()

def pairs(a,b):
    keys=set(a)|set(b)
    return dict(a2_count=len(a),a3_count=len(b),same=sum(a[k]==b[k] for k in set(a)&set(b)),
        a2_only=sorted(set(a)-set(b)),a3_only=sorted(set(b)-set(a)),
        changed=sorted(k for k in set(a)&set(b) if a[k]!=b[k]))

def exports(data):
    out=set()
    for l in data.decode(errors='replace').splitlines():
        p=l.split()
        if len(p)>=8 and p[4] in ('GLOBAL','WEAK') and p[6]!='UND':
            out.add((p[3],p[4],p[5],p[7]))
    return out

def receipt(zone,attempt):
    base=folder(zone,attempt)
    cfg=read(CONFIG)
    ref=cfg['profiles'][zone]
    proof=read(base/'pc.json')
    check(proof['status']=='PC_SHA_VERIFIED' and proof['receipts_sha256']==digest(base/'audit.tar.gz'),'PC')
    check(all(digest(base/n)==h for n,h in proof['files_set'].items()),'RECEIPT_DRIFT')
    m=read(base/'capture/manifest.json')
    check(proof['archive_sha256']==m['archive_sha256'] and not m['devices_used'] and not m['imports_performed'],'S0')
    plan=read(base/'plan.json')
    check(sha(json.dumps(plan,sort_keys=True).encode())==m['plan_sha256'],'S0_PLAN')
    identity=read(base/'identity.json')
    src=read(base/'source.json')
    g=read(base/'preflight.json')
    n=read(base/'native.json')
    x=read(R/('extra-schemas-'+zone+'.json'))
    pin=ref['reference_image_id']
    check(pin==m['image_id']==identity['config_id']==src['image']==g['actual_image_id']==x['image']==n['image'],'ID')
    check(ref['arm64_manifest']==m['repo_digest']==identity['manifest']==src['repo']==g['repo_digest'],'ARM')
    check(pin!=cfg['profiles']['a3' if zone=='a2' else 'a2']['reference_image_id'],'SEPARATE')
    if zone=='a3':
        meta=read(R/'image-q4-a3.json')
        check(meta['rootfs_diff_ids']==identity['diff_ids'] and meta['index_digest']==cfg['index_digest_a3'],'ROOTFS')
    check(identity['zip_sha256']==cfg['package']==digest(KIT),'ZIP')
    check(identity['tools']['q4_capture19.py']==digest(D/'q4_capture19.py'),'CAPTURE')
    check(x['probe_sha256']==digest(D/'q4_schemas19.py'),'SCHEMA_PROBE')
    check(g['checker_sha256']==digest(D/'target_check18.py') and g['status']=='PASSED','CHECKER')
    check(not any(a['devices_used'] for a in (src,x,g,n,identity)) and g['model_loaded'] is False and
          g['qualification_granted'] is False and x['qualification_granted'] is False,'SCOPE')
    check(g['hccl']['collective_called'] is False and g['hccl']['HcclAllReduce']=='dlsym' and src['hccl_matches'],'HCCL')
    check(n['required']==n['resolved']==g['shim_symbols'] and all('not found' not in s for s in n['linked']),'SHIM')
    old=read(LEGACY/'q4-nodevice-f202cd51719e.json')
    for key in ('rows','profiles','manifests','wheels','installed'):
        check(g[key]==old[key],key)
    if zone=='a2':
        check(all(g[k]==old[k] for k in ['op_schemas','imports','hccl','shim_symbols']),'A2_BASELINE')
    for k in set(x['schemas'])&set(g['op_schemas']):
        check(g['op_schemas'][k]==x['schemas'][k],k)
    check(g['kit_origin']==cfg['profiles']['a2']['reference_image_id'],'ORIGIN')
    return dict(identity=identity,pc=proof,source=src,preflight=g,native=n,plugins=plan['plugins'],
        skipped_symlinks=len(m['skipped']),gaps=m['coverage_gaps'],zip_sha256=digest(KIT),
        devices_used=False,qualification_granted=False),m,base

def content(base,inventory,names):
    docs={}
    libs={}
    with tarfile.open(base/'capture/sources.tar.gz','r|gz') as t:
        for a in t:
            if a.name not in names and not a.name.startswith('symbols/'):continue
            rec=inventory[a.name]
            if a.name.startswith('symbols/'):
                # Keep memory bounded for the largest (libtorch_cpu) table.
                path=rec['installed_path']
                libs[path]={'sha256':rec['library_sha256'],'table':rec['sha256'],'member':a.name}
                continue
            raw=t.extractfile(a).read()
            check(sha(raw)==rec['sha256'],'TAR')
            docs[a.name]=raw.decode('utf-8-sig').splitlines()
    return docs,libs

def compare_libs(a,b,base_a,base_b):
    def load(base,name):
        with tarfile.open(base/'capture/sources.tar.gz') as tar:
            return exports(tar.extractfile(name).read())
    result={}
    for p in sorted(a.keys()|b.keys()):
        v=result[p]=dict(a2=a.get(p),a3=b.get(p))
        if p not in a or p not in b:
            v['status']='MISSING'
        elif a[p]['sha256']==b[p]['sha256']:
            v['status']='SAME_BYTES'
        else:
            s=load(base_a,a[p]['member'])
            t=load(base_b,b[p]['member'])
            v.update(status='EXPORT_CHANGE' if s!=t else 'SAME_EXPORTS_DIFFERENT_BYTES',
                     removed=len(s-t),added=len(t-s),removed_sample=sorted(s-t)[:10],added_sample=sorted(t-s)[:10])
    return result

def scopes(files):
    groups={}
    for n,s in files.items():
        if n.startswith('symbols/'):continue
        group=n.split('/')[0]
        if group.startswith('cann_'):group=group.rsplit('_',1)[0]
        groups.setdefault(group,{})[n]=s['sha256']
    return groups

def detail(zone,gate):
    extra=read(R/('extra-schemas-'+zone+'.json'))
    return gate['preflight']['op_schemas']|extra['schemas']

def locate(lines,token):
    return [i for i,l in enumerate(lines,1) if token in l and not l.strip().startswith('#')]

def inspect_src(docs):
    checks={CAP:['HardwareCapability.QWEN4EXP_QSA_HOTPATH'],
        HARD:['AscendDeviceType.A3: HardwareProfile(','HardwareCapability.QWEN4EXP_QSA_HOTPATH,','MoECommPolicy.FUSED_OR_CAPACITY'],
        QSA:['self.fuse_indexer_projection = True','_main_fused_norm_rope_eligible(','triton_split_qkv_rmsnorm_mrope',
            'self._can_fuse_main_kv_store(', 'if not can_fuse_main_store:', 'self.impl.do_kv_cache_update(', 'def _dispatch_qsa('],
        W4:['class AscendW4A8DynamicLinearMethod','npu_grouped_matmul('],
        MOE:['MoECommPolicy.FUSED_OR_CAPACITY:','return MoECommType.FUSED_MC2'],
        A+'ops/fused_moe/shared_experts.py':['HardwareCapability.CANN_MEGAMOE_SHARED_EXPERT_FUSION'],
        A+'ascend_config.py':['HardwareCapability.MC2_FULLMESH_V2_COMM'],
        Q+'qsa_projection_quant.py':['def can_fuse_qsa_qkv_indexer_projection('],
        Q+'lightning_indexer.py':['use_qsa_hotpath()']}
    result={}
    for name,terms in checks.items():
        result[name]={t:locate(docs.get(name,[]),t) for t in terms}
        check(all(result[name].values()),'REVIEW_CHANGED_BRANCH '+name+' '+str(result[name]))
    return result

def kit_guards(z):
    markers={'qcache17':['not use_qsa_hotpath()', "pins.bind(m.impl,'do_kv_cache_update'"],
        'qspec17':['assert not use_qsa_hotpath()', 'm=inspect_site(model)'],
        'qdest17':['m=inspect_site(model)'],
        'qkv17':['qspec17.inspect_site(model)', 'qcache17.install(', 'qdest17.install('],
        'routes18':['DYNAMIC_W8A8_REQUIRED','QKV_LOGICAL_SHAPE'],
        'qroles17':["pins.bind(m,'_forward_prepared'","pins.bind(m,'forward',norm)"]}
    refs={}
    for key,terms in markers.items():
        name='profiles/text18/'+key+'.py'
        lines=z.read(name).decode().splitlines()
        refs[name]={t:locate(lines,t) for t in terms}
        check(all(refs[name].values()),'REVIEW_CHANGED_GUARD '+key)
    return refs

def assessment(i, active, diffs, schemas):
    if not active:return '未入包'
    if schemas or i in CACHED:return '需要适配'
    # Only the reviewed r1 QSA difference may be ancillary. The four guards
    # above and any unknown file/signature change remain blockers.
    if diffs and not (set(diffs)=={QSA} and i in BATCH|NORM|{15}):return '需要适配'
    if i in DIRECT:return '可复用'
    return '现场确认'

def advice(i):
    if i in BATCH:
        return ('r1 要求 W8A8 独立 QKV、NZ 无补齐、权重和尺度分片精确匹配。'
                '若合入索引投影或 W4A8 走 GMM，需按实际列区间和尺度读者另配。'
                +('另核八题同时调度及逐请求消费。' if i==10 else ''))
    if i in NORM:
        return ('若融合 QKV、RMSNorm、MRoPE，原 '+('旋转准备入口' if i in (6,22) else 'q_norm 和旋转消费入口')+
                 '可能不经过。按实际分派核对，不关闭融合来代替现场。')
    if i in (14,40):return '快速路径下 qcache17:34 拒绝，LIv2 可能合并主 KV 写入。需核实新写点、页布局、请求归属和真实读取。'
    if i==26:return '快速路径下 qdest17:20 经 qspec17:23 拒绝。核实 GBSA 输出缓冲及下一次残差读，原形状依赖 TP2。'
    if i==28:return '快速路径下 qkv17:156 经 qspec17:23 拒绝。重新核实首个有效键、分母贡献和门控读者。'
    return {3:'检查共享专家是否并入 MegaMoE，独立 act_fn 未命中时仅保留发现。',
        7:'核对合并后的 MLP 与超连接的实际消费，避免把分片当作全行。',
        12:'按本地词表的半开区间确定写入者，恢复原址字节。',
        13:'查实际 EP、选路与 fused MC2/AllToAll，核实专家 ID 和分发后的 MoE 输出。',
        15:'跟踪 GDN 原卷积槽和私有副本的别名，核实后续实际读者。',
        16:'检查 Conv3d 操作数、forward_oot 及真实图像消费。',
        17:'核对空间左上补零、时间维及真实图块进入投影。',
        19:'核实本地 BF16 词表矩阵、32 段逆序路径和 TP 汇聚。',
        23:'实际入口是 lm_head 的 mm/linear，注入 Inf 仅能证明输出代理，不经 qspec17.inspect_site。',
        32:'检查真实图块输入的 E4M3 舍入和投影。',
        38:'核对真实 HCCL 加载路径、全部成员和顺序。符号解析无法证明实际 collective 或未被融合绕过。',
        39:'检查本地矩阵 K 维和汇聚，截短乘积不证明累加溢出。'}.get(i,'')

def classify(src_a,src_b,docs,schema_a,schema_b):
    base=read(LEGACY/'targets.json')['q4']
    plans=base['rows']
    rows=[]
    with zipfile.ZipFile(KIT) as z:
        guards=kit_guards(z)
        impl=json.loads(z.read('manifest18.json'))
        check(len(plans)==41 and len(impl)==28,'INVENTORY')
        for i in range(1,42):
            old=plans[str(i)]
            spec=impl.get(str(i))
            check(bool(spec)==bool(old['profile']),'ROW')
            check(all(sha(z.read(k))==h for k,h in old['adapter_hashes'].items()),'ADAPTER')
            expected=dict(old['files'])
            files=set(expected)
            refs=[]
            for ref in old['references']:
                f=ref['file']
                if src_b.get(f,{}).get('sha256')!=ref['sha256']:continue
                if ref['entry_line']:
                    check(ref['entry'] in docs[f][ref['entry_line']-1],'ENTRY '+f)
                refs.append(ref)
            if i in BATCH|{3,4,13,34}:files.add(W4)
            if i in CACHED|BATCH|NORM|{33,35,41}:
                files.update((QSA,CAP,Q+'qsa_projection_quant.py',Q+'lightning_indexer.py'))
            if i in {3,7,13,38}:files.update((MOE,A+'ops/fused_moe/shared_experts.py',A+'ascend_config.py'))
            if spec:
                check(spec['version']==old['version'] and spec['site']==old['site_rule'],'VERSION')
                check(all(src_a.get(k,{}).get('sha256')==h for k,h in spec['files'].items()),'BLUE_FILE')
            ops=set(old['related_schemas'])
            if i in BATCH|{3,13,34}:ops.add('npu_grouped_matmul')
            if i in {3,7,13}:ops.update(('npu_dequant_swiglu_quant','npu_swiglu_group_quant'))
            if i in CACHED|{33,35,41}:ops.update(('npu_sparse_flash_attention','npu_lightning_indexer'))
            op_changed=[k for k in sorted(ops) if schema_a.get(k)!=schema_b.get(k)]
            paths={k:dict(a2=src_a.get(k,{}).get('sha256'),a3=src_b.get(k,{}).get('sha256')) for k in sorted(files)}
            different=[k for k,v in paths.items() if not v['a2'] or v['a2']!=v['a3']]
            status=assessment(i,spec,different,op_changed)
            review=advice(i) if spec else old['why_closed']
            pinned=sorted(k for k,h in spec['files'].items() if src_b.get(k,{}).get('sha256')!=h) if spec else []
            if pinned:review='r1 清单所列 '+ '、'.join(Path(k).name for k in pinned)+' 摘要变化。'+review
            if QSA in different and i==15:review='QSA 仅为补查，GDN 清单所列文件一致。另核 ChunkGatedDeltaRule 的精度和同步选项，确认算子选择。'+review
            if set(different)-{QSA} or op_changed:review='先复核源码或签名差异。'+review
            rows.append(dict(row=i,assessment=status,condition=review,profile=old['profile'],
                reference=old['registration'],target=old['object'],site=old['site_rule'],entry=old['entry'],
                version=old['version'],consumer=old['blue_actual'].get('consumer') or old['reader'],
                restore=old['restore'],native=old['native'],dispatch=old['dispatch'],files=paths,
                difference=different,kit_file_drift=pinned,guard_blocks_hotpath=bool(spec and i in CACHED),
                adapter_sha256=old['adapter_hashes'],same_source_locations=refs,
                schemas=sorted(ops),schema_changes=op_changed,onsite=None,qualification_granted=False))
    return rows,guards

def hardware_tables(a,b,raw_a,raw_b,legacy):
    result={}
    for zone,receipt,files in [('a2',a,raw_a),('a3',b,raw_b)]:
        p=read(R/('profile-'+zone+'.json'))
        check(p['sha256']==files[HARD]['sha256'] and p['image']==receipt['identity']['config_id'],'PROFILE_IDENTITY')
        check(p['probe_sha256']==digest(D/'q4_profiles19.py'),'PROFILE_PROBE')
        check(p['explicit_profile_query'] and not p['runtime_dispatch_observed']
              and not p['devices_used'] and not p['qualification_granted'],'PROFILE_SCOPE')
        for name in ('A2','A3'):
            v=p['profiles'][name]
            check(set(legacy[name]['flags'])<=set(v['capabilities']),'FEATURE_DRIFT')
            check(any('.'+v['moe']+',' in s for s in legacy[name]['policy']),'MOE_POLICY')
            check(v['qsa_hotpath']==('QWEN4EXP_QSA_HOTPATH' in v['capabilities']),'HOTPATH')
        result[zone]=p['profiles']
    return result

def compare(a2='r1',a3='r1'):
    a,ma,da=receipt('a2',a2)
    b,mb,db=receipt('a3',a3)
    raw_a,raw_b=ma['files'],mb['files']
    check((raw_a[QSA]['sha256'],raw_b[QSA]['sha256'])==REVIEWED_QSA,'UNREVIEWED_QSA')
    core=read(LEGACY/'targets.json')['q4']
    names={k for t in core['rows'].values() for k in t['files']}|{W4,CAP,QSA,MOE,A+'ops/fused_moe/shared_experts.py',
        A+'ascend_config.py',Q+'lightning_indexer.py',Q+'qsa_projection_quant.py'}
    _,la=content(da,raw_a,names)
    docs,lb=content(db,raw_b,names)
    libs=compare_libs(la,lb,da,db)
    pa,pb=scopes(raw_a),scopes(raw_b)
    sections={k:pairs(pa.get(k,{}),pb.get(k,{})) for k in sorted(pa.keys()|pb.keys())}
    sa=detail('a2',a)
    sb=detail('a3',b)
    rows,guards=classify(raw_a,raw_b,docs,sa,sb)
    key=core['hardware']['file']
    check(raw_b[key]['sha256']==core['hardware']['sha256'],'REVIEW_HARDWARE')
    table=core['hardware']['targets']
    verified=hardware_tables(a,b,raw_a,raw_b,table)
    a2_caps=set(verified['a2']['A2']['capabilities'])
    a3_caps=set(verified['a3']['A3']['capabilities'])
    delta=sorted(a3_caps-a2_caps)
    diff=dict(groups=sections,dynamic_libraries=libs,native_linked_same=a['native']['linked']==b['native']['linked'],
              schemas=pairs(sa,sb),schema_names=sorted(sb),no_registration=[k for k in sorted(sb) if not sb[k]],
              device_trial=False,qualification_granted=False,hardware=table,additional_a3_flags=delta,
              additional_a2_flags=sorted(a2_caps-a3_caps),profiles_agree=verified['a2']==verified['a3'],
              runtime_dispatch_observed=False,explicit_profiles=verified,
              a3_source=inspect_src(docs),guards=guards,tools_identical=a['identity']['tools']==b['identity']['tools'],
              distributions_same=a['source']['packages']==b['source']['packages'],cann_records_same=a['source']['cann']==b['source']['cann'],
              plugins_match=a['plugins']==b['plugins'],zip_sha256=digest(KIT))
    check(diff['tools_identical'],'TOOL_DRIFT')
    tally=dict(Counter(x['assessment'] for x in rows))
    both=dict(count=tally,registration_confirmed=False,qualification_granted=False,rows=rows)
    for name,data in [('a2-check',a),('a3-check',b),('image-diff',diff),('rows41',both)]:
        (R/(name+'.json')).write_bytes(pack(data))
    text=['# Qwen4 A3 逐行复核','',
          '基准是 [A2 镜像](a2-check.json) 与 [A3 镜像](a3-check.json) 实际提取的文件和同一份 r1 ZIP。'
          '见[文件、签名、硬件分派与动态库差异](image-diff.json)及[逐行源码、读者和恢复记录](rows41.json)。','',
          ' · '.join(k+' '+str(v) for k,v in tally.items())+'。共 41 行，其中 28 行在包内。','',
          '可复用指在已查入口上没有发现额外的软件适配要求。需要适配指官方 A3 分派或字节差异与当前入口不相容。'
          '现场确认指分派取决于实例条件。未入包沿用开发基线的缺口。所有行的 A3 设备验证和现场资格仍待核实。','',
          '清单 SHA 变化的行是 '+ '、'.join(str(x['row']) for x in rows if x['kit_file_drift'])+
          '。没有其他阻塞时，这种差异会使 r1 转到可能写入的 L2。只读授权下使用[独立发现](../upgrade19/README.md)。'
          '硬件能力表和[函数差异](dispatch-diff.json)均未证明运行时命中。','',
          '|库行|r1 入口|检查对象|判断|差异与下一步|','|---:|---|---|---|---|']
    for x in rows:
        text.append('|'+'|'.join(str(k).replace('|','/').replace('\n',' ') for k in
          [x['row'],x['profile'] or '仅普查',x['target'],x['assessment'],x['condition']])+'|')
    (R/'rows41.md').write_bytes(('\n'.join(text)+'\n').encode())
    print(tally,{k:(s['a2_count'],s['a3_count'],s['same']) for k,s in sections.items()},
          Counter(t['status'] for t in libs.values()),diff['schemas'])

if __name__=='__main__':compare()
