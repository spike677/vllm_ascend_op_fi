"""Offline enumeration from both A3 source bundles. No captured imports."""
import ast,re,json,tarfile,hashlib
from compare_source_a3 import load
from post2_delta import profile
from v4_1214 import OUT,P,pack,sha

def enumerate_arch(family,tag):
    receipt,files=load(next(P.glob(tag+'*-s0-r1-pc.json')))
    root=json.loads(next(P.glob(tag+'*-s0-r1-pc.json')).read_bytes())['pc_directory']
    source={}
    with tarfile.open(root+'/output/capture/sources.tar.gz','r|gz') as t:
        for e in t:
            if e.name.startswith('vllm_ascend/') and e.name.endswith('.py'):
                b=t.extractfile(e).read()
                assert sha(b)==files[e.name]
                source[e.name]=b.decode()
    tree=ast.parse(source['vllm_ascend/device/hardware_profile.py'])
    a,b=[profile(tree,s) for s in ('A2','A3')]
    diff=sorted(set(a['capabilities'])^set(b['capabilities']))
    policies={k:[v,b['policies'][k]] for k,v in a['policies'].items() if b['policies'][k]!=v and k!='_device_type'}
    focus=['CANN_MEGAMOE_SHARED_EXPERT_FUSION','RMS_NORM_CAST','MM_REDUCE_SCATTER_BF16',
           'MOE_DISPATCH_EXTRA_ARGS','CANN_MEGAMOE','NPU_TOP_K_TOP_P','GRAPH_MM_REDUCE_SCATTER_FUSION']
    flags={k:dict(A2=k in a['capabilities'],A3=k in b['capabilities'],
                  declared=bool(re.search(r'\b'+k+r'\s*=',source['vllm_ascend/device/hardware_profile.py'])))
           for k in sorted(set(focus+diff))}
    pattern=re.compile(r'\b(?:AscendDeviceType\.(?:A2|A3)|'+
                 '|'.join(list(flags)+list(policies))+
                 r'|mmrs_fusion|need_extra_args|use_cann_megamoe|enable_fused_mc2|is_mega_moe_supported|enable_shared_expert_dp|is_shared_expert_fusion_enabled|shared_expert_fusion|npu_mm_reduce_scatter_base|npu_rms_norm_cast)\b')
    paths={}
    for path,txt in sorted(source.items()):
        hits={i:sorted(set(pattern.findall(l))) for i,l in enumerate(txt.splitlines(),1)
              if not l.strip().startswith('#') and pattern.search(l)}
        if hits:paths[path]=dict(sha256=files[path],lines=hits)
    forecast=(P/f'official-{family}-forecast-r1.json').read_bytes()
    pred=json.loads(forecast)
    assert receipt['image_id']==pred['image']
    picks={}
    for row in pred['rows']:
        if row['state']!='EXPECTED_OPEN':continue
        name=row['internal_name']
        if name=='generic.logits.random':
            # This trial demands greedy sampling. No stochastic top-p branch.
            picks[name]=dict(crosses=False,scope='gathered logits -> greedy argmax',verify=['TP8 control','real weights'])
        elif name=='b3.row38.communication_quant.entry':
            picks[name]=dict(crosses=True,scope='MoE/TP reduction producer selection may bypass all_reduce',
                      verify=['A3 actual TP entry and EP dispatch path','TP8 control','real weights'])
        else:raise ValueError(name)
    assert len(picks)==(2 if family=='v4' else 0)
    return dict(family=family,identity=receipt,forecast=sha(forecast),deployment=pred['deployment'],
                profile_lines=[a['line'],b['line']],policies=policies,capabilities=flags,
                expected_open=picks,source_branches=paths,device_verified=False,qualification_granted=False)

if __name__=='__main__':
    for model,tag in [('v4','v0.30.0-a3-fae'),('v41','v0.32.0rc1-a3-cee')]:
        data=enumerate_arch(model,tag)
        print(model,len(data['source_branches']),data['policies'],{k:(v['A2'],v['A3']) for k,v in data['capabilities'].items()})
        (OUT/(model+'-hardware.json')).write_bytes(pack(data))
