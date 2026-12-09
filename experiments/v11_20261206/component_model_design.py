"""Offline A2 design audit. Does not import model code or grant bindings.

Outputs are proposals and observations only. Source-only fixtures cannot
establish a deployed runner, tensor layout, consumption or restoration.
"""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DOCS=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
OUT=DOCS/'a2-component-model-20261209'

# Interface obligations deliberately omit current operator/class spellings.
# The bindings retain those spellings and exact source references separately.
INTERFACES=[
 ('Topology','Replace a real module return with matching structure and valid rows'),
 ('Operator','Prove a numerical consumer reads the replacement, tracking aliases and copies'),
 ('Operator','Prove an opaque recurrent operator reads its designated numerical input'),
 ('Quantization','Identify actual linear operands, scale roles and quantization method'),
 ('Quantization','Join a dynamic quant producer and the actual matrix-multiply consumer'),
 ('Quantization','Join prepared floating producer to exactly one consumer in the same frame'),
 ('Quantization','Replace a real matrix-multiply result after its calculation'),
 ('Quantization','Identify the actual LM-head matrix multiply and owning vocabulary partition'),
 ('Runner','Associate gathered vocabulary rows with the real sampler and request frame'),
 ('Topology','Identify a real visual convolution, its parameters and numerical consumer'),
 ('AttentionCache','Prove natural base/view alias semantics at the attention destination'),
 ('AttentionCache','Identify a real attention result and its downstream numerical read'),
 ('AttentionCache','Identify fused rotary operands, positions and actual consumption'),
 ('AttentionCache','Identify rotary operands inside compressed attention preprocessing'),
 ('AttentionCache','Identify immutable pre-rotary source for the approved reference calculation'),
 ('AttentionCache','Identify new key/value writer, valid rows and post-write bytes'),
 ('AttentionCache','Join request generation, token row, state owner, slot and page generation'),
 ('AttentionCache','Prove the full attention reader consumes the owned cache bytes'),
 ('AttentionCache','Prove the paged reader consumes the owned cache bytes'),
 ('AttentionCache','Drain readers, restore and verify bytes before legal page release'),
 ('AttentionCache','Identify a permitted same-request destination slot after the writer'),
 ('Runner','Identify actual random noise and the probability division consuming it'),
 ('SharedControl','Prove actual TP membership and all-rank admission/rejection protocol'),
 ('Operator','Identify the actual collective send buffer and group'),
 ('Native','Arm, observe real collective ABI call and disarm the owned region'),
 ('Native','Acquire and submit an owned region under the declared ABI limits'),
 ('Native','Prove consumption, restore and release under the declared ABI'),
 ('Native','Overwrite the approved input region in the same storage for one real consumer'),
 ('AttentionCache','Capture all valid token rows of the real attention output'),
 ('Native','Temporarily overwrite the approved residual subregion and restore after consumption'),
 ('Native','Lease the approved value-cache tail after its real writer until its consumer'),
 ('Storage','Write an owned physical weight region without confusing packed/logical elements'),
 ('Storage','Write the approved scale/vocabulary subregion with real shard ownership'),
 ('Storage','Snapshot physical storage, restore exact bytes and verify completion'),
 ('Storage','Snapshot and restore a dense logical subregion with exact bounds'),
 ('Runner','Join real model steps, prepared rows, sampling and request frame lifecycle'),
 ('SharedControl','Prove host entry, function identity and exclusive binding ownership'),
 ('SharedControl','Drain, fence, clean and audit all ranks without claiming uncertain recovery'),
]

PRIMITIVES={
 'norm_output':('bf16','element','private output','logical read/private write'),
 'activation_precision':('bf16','element','private output','contiguous bit view'),
 'weight_requant':('int8','element','persistent via caller','exact physical snapshot/restore'),
 'bit_flip_sign':('int8','element','persistent via caller','bit view + exact physical restore'),
 'nonfinite_row':('bf16','last valid row','private output','rank2 + valid token ownership'),
 'key_integer_token_post':('bf16','token over heads/channels','persistent via caller','rank3 logical K + validity flag + cache ownership'),
 'mantissa':('fp16/bf16/fp32','element','private output','contiguous bit view; finite payload policy'),
 'key_quant':('fp16/bf16/fp32','token/head','persistent via caller','rank3; same shape/dtype/device reference; cache ownership'),
 'activation_quant':('numeric input; output int8; scale retains dtype','token/batch','private operands','rank2 + scale count equals rows; actual DQ/QMM pair'),
}


def load(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(name,data):
    (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def source_fact(path,entries=None):
    tree=ast.parse(path.read_bytes())
    definitions=[n.name for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))]
    if entries and not set(entries).issubset(definitions):raise ValueError('SOURCE_FIXTURE_DEFINITION_MISSING')
    return dict(path=str(path.relative_to(ROOT)).replace('\\','/'),sha256=sha(path),definitions=definitions,
                evidence_level='SOURCE_ONLY_NOT_RUNTIME')


def profile_v2(group):
    base=ROOT/'.codex-tmp/v2-20261209'/group
    survey=load(base/'survey-before.json'); identities=load(base/'runner-identity-before.json')
    require={r['rank'] for r in survey['ranks']}
    if require!={x['rank'] for x in identities} or len(identities)!=len(require):
        raise ValueError('FIXTURE_MISSING_RANK')
    profiles=[]
    for rank in survey['ranks']:
        inv=rank['model_capabilities'];mods=inv['modules'];config=inv['config']
        quant=Counter(m['quantization']['scheme'] for m in mods if m.get('quantization'))
        parameters=Counter(p['dtype'] for m in mods for p in m.get('parameters',{}).values())
        physical=Counter(str(p.get('physical_layout')) for m in mods for p in m.get('parameters',{}).values())
        ident=next(x for x in identities if x['rank']==rank['rank'])
        profiles.append(dict(rank=rank['rank'],config=config,runner=ident['runner'],runner_sha256=ident['source_sha256'],
            runner_implementation='v2_candidate_not_bound',layer_types=dict(Counter(config.get('layer_types',[]))),
            quantization_methods=dict(quant),parameter_dtypes=dict(parameters),physical_layouts=dict(physical),
            topology=dict(moe_experts=config.get('num_experts'),
                vision_conv3d=inv['features']['vision_conv3d'].get('value'),
                gated_residual_sites=[m['path'] for m in mods if 'gated' in m['type'].lower() and 'norm' in m['type'].lower()]),
            speculative=dict(enabled=ident['speculative_config']!='None',implementation='disabled' if ident['speculative_config']=='None' else 'unknown'),
            foundation=rank['deployment']['foundation'],name_states=rank['deployment']['name_states']))
    return dict(group=group,evidence=[dict(path=str((base/f).relative_to(ROOT)).replace('\\','/'),sha256=sha(base/f))
            for f in ('survey-before.json','runner-identity-before.json')],ranks=profiles,
            gaps=['C36_V2_IMPLEMENTATION_PENDING','C37_LIVE_BINDING_UNPROVEN','LAYOUT_PHYSICAL_NOT_OBSERVED',
                  'C23_C38_REUSE_REQUIRES_RUNTIME_PROOF'],injection_allowed=False),survey


def applicability(survey,catalog):
    """Design calculation: known contradictions first, then unresolved proof.

    A catalogued primitive or a matching class is never sufficient for enable.
    Keep measured runtime state alongside the offline prediction and explain
    priority differences instead of overwriting the original observation.
    """
    out=[]
    roles={r['id']:r['semantic_role'] for r in catalog['role_declarations']}
    for name in sorted(survey['public_names']):
        reasons=set();known_false=set();missing=set()
        definitions=[x for x in catalog['recipes'] if x['public_name']==name]
        for r in survey['ranks']:
            inv=r['model_capabilities'];launch=r['environment']['launch'];cfg=inv['config']
            mods=inv['modules'];actual=r['deployment']['public_names'][name]
            ids={c for d in definitions for c in d['required_contract_ids']}
            visual=any(roles[role].startswith('vision.') for d in definitions for role in d['role_ids'])
            if visual and inv['features']['vision_conv3d'].get('value') is False:
                known_false.add('MODEL_VISUAL_CONV_ABSENT')
            if name=='quant.batch_scale_crowding' and launch['max_num_seqs']<2:
                known_false.add('MULTI_REQUEST_BATCH_REQUIRED')
            if 'C30' in ids and cfg.get('hidden_size')!=5120:
                known_false.add('CURRENT_ROW26_RESIDUAL_GEOMETRY_UNSUPPORTED')
            if 'C32' in ids:
                weights=[m['parameters'].get('weight') for m in mods if m['path'].endswith('.self_attn.o_proj')]
                if weights and all(w is not None and w['dtype']!='torch.int8' for w in weights):
                    known_false.add('CURRENT_WEIGHT_INT8_GUARD')
            for c in ids:
                if r['deployment']['bindings'][c]['status']!='PASS':missing.add(c)
            if actual.get('reason'):reasons.add(actual['reason'])
        state='unavailable' if known_false else 'unknown'
        # No live confirmation is run by this design tool, even if a fixture
        # were supplied with every contract PASS. No availability promotion.
        if not known_false and not missing:missing.add('LIVE_CONFIRMATION_NOT_RUN')
        observed=survey['public_names'][name]
        out.append(dict(public_name=name,proposed_state=state,observed_state=observed,
            known_false=sorted(known_false),unproven=sorted(missing),observed_reasons=sorted(reasons),
            difference=None if state==observed else 'DESIGN_EVALUATES_DTYPE_BEFORE_FOUNDATION; current runtime stops earlier',
            allowed=False,qualification_granted=False))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    catalog=load(DOCS/'entry-contract-catalog.json')
    assert len(INTERFACES)==38 and len(catalog['contracts'])==38
    split=[]
    for c,(component,obligation) in zip(catalog['contracts'],INTERFACES):
        assert c['id']==f'C{len(split)+1:02}'
        split.append(dict(id=c['id'],component=component,interface_requirement=obligation,
            semantic_constraints_retained=dict(input=c['input_roles'],output=c['output_roles'],
                consumer=c['consumer_obligation'],recovery=c['recovery_obligation']),
            current_implementation=dict(title=c['title'],fixed_layer=c['fixed_layer'],
                source_refs={k:catalog['source_references'][k] for k in c['source_refs']}),
            dependent_public_names=c['public_names'],qualification_granted=False))
    write('contract-split-38.json',split)
    lines=['# 38个契约：接口与实现拆分（设计）','','原契约的数学、消费和恢复条件全部保留；通用接口不是放宽现有实现准入。', '',
           '| 契约 | 组件 | 通用要求 | 当前实现/绑定 |','|---|---|---|---|']
    lines += [f"| {r['id']} | {r['component']} | {r['interface_requirement']} | {r['current_implementation']['title']}；{', '.join(r['current_implementation']['source_refs'])} |" for r in split]
    (OUT/'contract-split-38.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Declare every public numeric primitive, retaining source predicates.
    primitive_source=ROOT/'fault_injection/b3/primitives.py';tree=ast.parse(primitive_source.read_bytes())
    public=[n for n in tree.body if isinstance(n,ast.FunctionDef) and not n.name.startswith('_')]
    assert {n.name for n in public}==set(PRIMITIVES)
    primitives=[]
    for n in public:
        dtype,granularity,lifetime,layout=PRIMITIVES[n.name]
        primitives.append(dict(id='primitives.'+n.name,dtype=dtype,granularity=granularity,lifetime=lifetime,
            layout_capabilities=layout,guards=[ast.unparse(x.test) for x in ast.walk(n) if isinstance(x,ast.If)],
            source_sha256=sha(primitive_source),lines=[n.lineno,n.end_lineno]))
    mod=ast.parse((ROOT/'fault_injection/b3/generic_catalogue.py').read_bytes())
    modes=ast.literal_eval(next(n.value for n in mod.body if isinstance(n,ast.Assign)))
    for target,items in modes.items():
        for mode in items:
            primitives.append(dict(id=f'generic.{target}.{mode}',dtype='int8' if target=='weight' else 'fp16/bf16/fp32',
                granularity='matrix:4 elements' if target=='weight' and mode=='bitflip_sign' else
                    ('row:1 element' if target=='logits' else 'call:1 element') if mode in ('bitflip_sign','bitflip_exponent','nan','inf') else 'full logical range',
                lifetime='persistent via caller' if target in ('weight','kv') else 'private output',
                layout_capabilities='logical view + exact backing-byte restore' if target in ('weight','kv') else 'logical view + private output',
                seed=42,source_sha256=sha(ROOT/'fault_injection/b3/generic.py'),
                extension='BF16 weight remains rejected by existing transform' if target=='weight' else None))
    write('primitive-applicability.json',primitives)
    profiles=[];states={}
    for group in ('qwen38-w05','qwen4-w01'):
        profile,survey=profile_v2(group);profiles.append(profile);states[group]=applicability(survey,catalog)
    bootstrap=ROOT/'.codex-tmp/contracts-evidence/ca63-regression-r1-w01-originals/ca63-regression-r1-w01/bootstrap.json'
    original=load(bootstrap); ranks=[];target_specs=[];target_sets={}
    for row in original['ranks']:
        v=row['value'];ranks.append(dict(rank=row['rank'],foundation=v['shared_contracts']['foundation'],
            recipe_count=len(v['recipes']),scope='bootstrap before foundation binding; historical completed reviews are separate'))
        for name,record in v['recipes'].items():
            definition=next((x for x in catalog['recipes'] if x['internal_name']==name),None)
            if definition:
                targets=record.get('targets',[])
                target_sha=hashlib.sha256(json.dumps(targets,sort_keys=True).encode()).hexdigest()
                target_sets[target_sha]=targets
                target_specs.append(dict(rank=row['rank'],public_name=definition['public_name'],internal_name=name,
                    target_spec=dict(exact_role_priority_0=record.get('recipe',{}).get('scope'),
                        declared_role_ids=definition['role_ids'],fallback='disabled_pending_approval',proxy=False),
                    original_rejection=record.get('reason',record.get('error')),
                    target_count=len(targets),target_set_sha256=target_sha,
                    implementation_equivalence='PENDING_APPROVED_RESOLVER_IMPLEMENTATION'))
    profiles.insert(0,dict(group='026-qwen38-ca63-r1-bootstrap',evidence=[dict(path=str(bootstrap.relative_to(ROOT)).replace('\\','/'),sha256=sha(bootstrap))],
        ranks=ranks,runner='V1 historical deployment',gaps=['bootstrap is before binding; no new-driver or new-adapter verification'],injection_allowed=False))
    states['026-qwen38-ca63-r1-bootstrap']=[]
    for name in sorted({r['public_name'] for r in catalog['recipes']}):
        needed={c for r in catalog['recipes'] if r['public_name']==name for c in r['required_contract_ids']}
        missing=sorted({c for rank in original['ranks'] for c in needed
                        if rank['value']['shared_contracts']['bindings'][c]['status']!='PASS'})
        actual=[r['value']['shared_contracts']['public_names'][name]['state'] for r in original['ranks']]
        states['026-qwen38-ca63-r1-bootstrap'].append(dict(public_name=name,proposed_state='unknown',
            observed_state=actual[0] if len(set(actual))==1 else 'rank_disagreement',unproven=missing,
            difference=None if set(actual)=={'unknown'} else 'BOOTSTRAP_COMPONENT_EVIDENCE_DIFFERS',allowed=False))
    write('target-specs-baseline.json',dict(rows=target_specs,target_sets=target_sets,
        source_sha256=sha(bootstrap),equivalence_status='BASELINE_RECORDED_NEW_RESOLVER_NOT_IMPLEMENTED'))
    source_root=ROOT/'.codex-tmp/v2-offline-032'
    files=['vllm/transformers_utils/configs/deepseek_v41.py',
           'vllm_ascend/models/deepseek_v41/model.py','vllm_ascend/models/deepseek_v41/cache_config.py',
           'vllm_ascend/models/glm5next/model.py','vllm_ascend/models/glm5next/cache_config.py']
    static=[source_fact(source_root/f) for f in files]
    configs=load(source_root/'transformers-configs.json')
    for row in configs['files']:
        text=row.get('source',row.get('text'))
        if text is None:raise ValueError('CONFIG_SOURCE_MISSING')
        if hashlib.sha256(text.encode()).hexdigest()!=row['sha256']:raise ValueError('CONFIG_SOURCE_SHA')
        static.append(dict(path=row['path'],sha256=row['sha256'],evidence_level='SOURCE_ONLY_NOT_RUNTIME',
            definitions=[n.name for n in ast.parse(text).body if isinstance(n,ast.ClassDef)]))
    profiles.append(dict(group='032rc1-source-bundle',models=['DeepSeek-V4.1','GLM5Next'],evidence=static,
        profiles=[dict(model=m,runner='UNKNOWN_NO_LIVE_RUNNER',layout='UNKNOWN_NO_TENSORS',quantization='UNKNOWN_NO_MODEL_ARTIFACT',
            attention_candidate=a,topology_candidate=t,implementation_state='SOURCE_CANDIDATE_ONLY',
            gaps=['LIVE_INVENTORY_REQUIRED','CACHE_OWNER_GROUPS_UNPROVEN','QUANT_LAYOUT_UNPROVEN','CONSUMER_AND_RECOVERY_UNPROVEN'])
            for m,a,t in [('DeepSeek-V4.1','compressed MLA + index cache','MoE/vision/config flattening'),
                          ('GLM5Next','MLA + compressed index + circular tail + KDA','MHC + dense/sparse layer config')]],
        injection_allowed=False))
    write('fixture-profiles.json',profiles);write('name-state-reconciliation.json',states)
    write('design-audit.json',dict(status='DESIGN_ONLY_PENDING_APPROVAL',fixture_groups=len(profiles),source_models=2,
        contracts=len(split),primitive_entries=len(primitives),target_public_names=len({r['public_name'] for r in target_specs}),
        state_comparisons={g:dict(names=len(rows),differences=[r['public_name'] for r in rows if r['difference']],
            states=dict(Counter(r['proposed_state'] for r in rows))) for g,rows in states.items()},
        product_changed=False,live_confirmation_executed=False,qualification_granted=False))
    print(json.dumps(load(OUT/'design-audit.json'),ensure_ascii=True))


if __name__=='__main__':main()
