"""Compare per-prefill statistics; preserve all restoration discrepancies."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

HERE=Path(__file__).resolve().parent
METRICS=('Max','Min','Mean','Norm')


def tensors(value,path=''):
    if isinstance(value,dict):
        if any(k in value for k in METRICS):
            yield path,{k:value.get(k) for k in ('type','dtype','shape')+METRICS}
        else:
            for k,v in value.items():yield from tensors(v,path+'/'+str(k))
    elif isinstance(value,list):
        for k,v in enumerate(value):yield from tensors(v,path+'/'+str(k))


def equal(a,b):
    return json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True)


def nonfinite(value):
    return any(isinstance(v,float) and not math.isfinite(v) for t in value.values() for k,v in t.items() if k in METRICS)


def main():
    p=argparse.ArgumentParser();p.add_argument('attempt');a=p.parse_args()
    raw=HERE/'evidence'/a.attempt/'evidence/report.json'
    report=json.loads(raw.read_text(encoding='utf-8'))
    assert report['status']=='COMPLETED_PENDING_REVIEW', 'FAILED_RUN_NOT_DELIVERABLE'
    steps=report.get('capture_steps',2 if report.get('capture_scope')=='prefill_decode1' else 1)
    two=steps>1
    suffix='prefill-decode'+str(steps-1) if two else 'first-token'
    archive=HERE/'artifacts'/(a.attempt+'-msprobe-mix-'+suffix+'.zip')
    result=dict(schema='qwen38.prefill.mix.chains.v1',attempt=a.attempt,case=report['case'],
                report_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),ranks=[],
                caveat='Nonfinite Max/Min/Mean/Norm are summary values, not tensor-element NaN counts. '
                       'Input scratch buffers and persistent states may differ before injection; first global difference is not necessarily causal.')
    with zipfile.ZipFile(archive) as z:
        ranks={}
        for rank in (0,1):
            names=sorted([n for n in z.namelist() if n.startswith(f'msprobe_rank{rank}/') and n.endswith('/dump.json')],
                         key=lambda n:int(re.search(r'/step(\d+)/',n)[1]))
            expected=(2 if report['case']=='alias_g22' else 8)*steps
            assert len(names)==expected,(rank,len(names),expected)
            rankdata=[];parents=[];origins=[]
            for name in names:
                d=json.loads(z.read(name));assert d['level']=='mix'
                construct=json.loads(z.read(name.replace('dump.json','construct.json')))
                assert construct,'EMPTY_CONSTRUCT'
                parents.append(construct)
                stack=json.loads(z.read(name.replace('dump.json','stack.json')))
                origins.append({node:frames[0] if frames else None for nodes,frames in stack.values() for node in nodes})
                rankdata.append({node:dict(tensors(value)) for node,value in d['data'].items()})
            per_phase=len(names)//2
            summaries=[]
            for request in range(per_phase):
                normal,fault=[rankdata[phase*per_phase+request] for phase in range(2)]
                order=list(normal)
                added=[n for n in fault if n not in normal]
                common=[n for n in order if n in fault]
                changes=[n for n in common if not equal(normal[n],fault[n])]
                origin=origins[per_phase+request]
                model_nodes=[n for n in common if n.startswith('Module.') or '/vllm-workspace/' in str(origin.get(n))]
                first_model_changed=next((n for n in changes if n in model_nodes),None)
                interesting=[]
                def add(label,items):
                    for n in items:
                        if n not in common:continue
                        existing=next((x for x in interesting if x['node']==n),None)
                        if existing is not None:
                            existing['role']+='; '+label
                        else:
                            interesting.append(dict(role=label,node=n,normal=normal[n],fault=fault[n]))
                def add_parent_semantic(label,fragment,prefix):
                    candidates=[]
                    for phase,values in enumerate((normal,fault)):
                        parent=parents[phase*per_phase+request]
                        candidates.append([n for n in values if n.startswith(prefix) and fragment in str(parent.get(n))])
                    if all(len(x)==1 for x in candidates):
                        keys=[x[0] for x in candidates]
                        interesting.append(dict(role=label,node=keys[0],phase_nodes=dict(zip(('normal','fault'),keys)),
                            alignment='same construct parent module and unique API kind; occurrence numbers are not assumed equal',
                            normal=normal[keys[0]],fault=fault[keys[1]]))
                add('earliest_global_statistics_difference',changes[:1])
                add('earliest_framework_or_module_statistics_difference',[first_model_changed] if first_model_changed else [])
                add('earliest_fault_nonfinite_summary',[n for n in common if nonfinite(fault[n])][:1])
                if report['case']=='under4':
                    add('norm_boundary',[n for n in common if 'layers.0.input_layernorm' in n][:1])
                    add('norm_api_before_return_hook',[n for n in common if 'gemma_rms_norm' in n][:1])
                    add('first_real_quantization_consumer',[n for n in common if 'npu_dynamic_quant' in n][:1])
                elif report['case']=='39op':
                    add('projection_boundary',[n for n in common if 'layers.0.' in n and 'proj' in n][:2])
                    add('projection_api_before_postwrite',[n for n in common if 'npu_quant_matmul' in n][:1])
                    add('downstream_consumer',[n for n in common if 'causal_conv1d' in n][:1])
                else:
                    add('target_attention_boundary',[n for n in common if 'layers.31.self_attn.attn.' in n][:1])
                    add_parent_semantic('first_real_gate_consumer','layers.31.self_attn.Qwen3NextAttention','Tensor.__mul__.')
                    add_parent_semantic('o_proj_dynamic_quant_consumer','layers.31.self_attn.o_proj.','NPU.npu_dynamic_quant.')
                    add_parent_semantic('o_proj_quant_matmul','layers.31.self_attn.o_proj.','NPU.npu_quant_matmul.')
                    add('target_gate_and_projection',[n for n in common if 'layers.31.self_attn.' in n and ('o_proj' in n or 'gate' in n)][:3])
                add('downstream_layer',[n for n in common if 'layers.32.' in n and 'Module.' in n][:1])
                add('final_norm',[n for n in common if 'Module.language_model.model.norm.' in n][-1:])
                add('logits',[n for n in common if 'logits_processor' in n][-1:])
                first_node=changes[0] if changes else None
                first_parent=str(parents[per_phase+request].get(first_node)) if first_node else ''
                layer_match=re.search(r'\.layers\.(\d+)\.',str(first_node)+' '+first_parent)
                location=('decoder layer '+layer_match[1]) if layer_match else ('embedding before decoder layer 0' if 'embed' in (str(first_node)+' '+first_parent).lower() else 'model-level or instrumentation; no numbered layer proven')
                summaries.append(dict(statistics_scope='whole concurrent batch' if report['case']=='alias_g22' else 'one request',
                    request_indices=list(range(len(next(x for x in report['runs'] if x['stage']=='baseline')['outputs']))) if report['case']=='alias_g22' else [request//steps],
                    first_changed_location=location,first_changed_parent=first_parent,request_index=request//steps,forward_kind='prefill' if request%steps==0 else 'decode'+str(request%steps),steps=dict(normal=request,fault=per_phase+request),
                    nodes=dict(normal=len(normal),fault=len(fault)),
                    first_changed=changes[0] if changes else None,
                    first_changed_layer=next((int(m[1]) for n in changes[:1] if (m:=re.search(r'\.layers\.(\d+)\.',n+' '+str(parents[per_phase+request].get(n))))),None),
                    first_changed_origin=origin.get(changes[0]) if changes else None,
                    first_model_changed=first_model_changed,
                    first_model_nonfinite_summary=next((n for n in model_nodes if nonfinite(fault[n])),None),
                    first_changed_causal_chain=next((x['node'] for x in interesting if any(k in x['role'] for k in ('norm_boundary','real_quantization_consumer','projection_boundary','downstream_consumer','target_attention_boundary','real_gate_consumer','o_proj_')) and not equal(x['normal'],x['fault'])),None),
                    first_nonfinite_causal_chain=next((x['node'] for x in interesting if any(k in x['role'] for k in ('norm_boundary','real_quantization_consumer','projection_boundary','downstream_consumer','target_attention_boundary','real_gate_consumer','o_proj_')) and nonfinite(x['fault'])),None),
                    first_nonfinite_summary=next((n for n in fault if nonfinite(fault[n])),None),
                    first_new_nonfinite_summary=next((n for n in common if nonfinite(fault[n]) and not nonfinite(normal[n])),None),
                    changed_nodes=changes,chain=interesting,
                    recovery_statistics='not collected; complete tensor hashes and raw byte comparisons are separate',
                    missing_fault=[n for n in normal if n not in fault],added_fault=added))
            ranks[rank]=rankdata
            result['ranks'].append(dict(rank=rank,forwards=summaries))
        cross=[]
        for step,(left,right) in enumerate(zip(ranks[0],ranks[1])):
            common=[n for n in left if n in right]
            cross.append(dict(step=step,common_nodes=len(common),same_statistics=sum(equal(left[n],right[n]) for n in common),
                              different_statistics=[n for n in common if not equal(left[n],right[n])]))
        result['cross_rank']=cross
    out=HERE/'artifacts'/(a.attempt+'-msprobe-mix-'+suffix+'.chains.json')
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(path=str(out),bytes=out.stat().st_size,ranks=[dict(rank=r['rank'],prefills=[dict(nodes=x['nodes'],first_changed=x['first_changed'],first_nonfinite=x['first_nonfinite_summary']) for x in r['forwards']]) for r in result['ranks']]),indent=2))


if __name__=='__main__':main()
