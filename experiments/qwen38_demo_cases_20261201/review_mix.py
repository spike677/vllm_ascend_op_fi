"""Actual schedule, full-model coverage, reference and transparency review."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile
from review_demo import review as product_review, signature, answers

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser();p.add_argument('attempt');a=p.parse_args()
    raw=(HERE/'evidence'/a.attempt/'evidence/report.json').read_bytes();r=json.loads(raw)
    assert r['status']=='COMPLETED_PENDING_REVIEW','RUN_FAILED'
    rows={x['stage']:x for x in r['runs']}
    research=r['case']=='alias_g22'
    capture_steps=r.get('capture_steps',2 if r.get('capture_scope')=='prefill_decode1' else 1)
    two=capture_steps>1
    suffix='prefill-decode'+str(capture_steps-1) if two else 'first-token'
    historical_exact=True
    if not research:
        reviewed=product_review(r)
        assert reviewed['structural_passed'],reviewed['issues']
        for phase in ('baseline','fault'):
            assert signature(rows[phase])==signature(rows['capture_'+phase]),'OBSERVER_FULL_HASH_DRIFT'
            assert answers(rows[phase])==answers(rows['capture_'+phase]),'OBSERVER_ANSWER_DRIFT'
        reference=HERE/'evidence'/('h6' if r['case']=='under4' else 'h10')/'evidence/report.json'
        ref=json.loads(reference.read_bytes());rr={x['stage']:x for x in ref['runs']}
        for phase in ('fault','fault_repeat'):
            assert answers(rows[phase])==answers(rr[phase]),'ACCEPTED_REFERENCE_DRIFT'
        windows=r['statistics_windows'][-1]
    else:
        reviewed=dict(structural_passed=True,mode='research only')
        full_signature=lambda row:[x['trace']['steps'] for x in row['ranks']]
        research_answers=lambda row:[(x['text'],x['token_ids']) for x in row['outputs']]
        ref=json.loads((HERE.parent/'historical_three_qwen38_20261130/evidence/g22/evidence/report.json').read_bytes())
        expected=next(x for x in ref['runs'] if x['stage']=='fault')
        if r.get('selection'):expected=dict(expected,outputs=[expected['outputs'][i] for i in r['selection']['selected_indices']])
        assert research_answers(rows['fault'])==research_answers(rows['fault_repeat'])
        historical_exact=research_answers(rows['fault'])==research_answers(expected)
        if r.get('historical_comparison'):
            assert len([o for o in rows['fault']['outputs'] if re.search(r'!{8,}',o['text'])])>=6
            assert 1<=r['target_first_different_token']<=capture_steps
        else:assert historical_exact
        assert all(x['resources_zero'] for row in r['runs'] for x in row['ranks'])
        for phase,mix in (('baseline','baseline_repeat'),('fault','fault_repeat'),('off','health')):
            assert full_signature(rows[phase])==full_signature(rows[mix])
        assert r['recovery_exact'] and r['observer_transparent']
        assert full_signature(rows['baseline'])==full_signature(rows['off'])==full_signature(rows['health'])
        windows=[dict(rank=x['rank'],**x['mix']) for x in rows['fault']['ranks']]
    expected_phases=2;requests=len(rows['baseline']['outputs']);prefills=1 if research else 4
    coverage=[]
    with zipfile.ZipFile(HERE/'artifacts'/(a.attempt+'-msprobe-mix-'+suffix+'.zip')) as z:
        for rank,data in enumerate(windows):
            assert data['rank']==rank
            assert len(data['windows'])==expected_phases*prefills*capture_steps
            for window in data['windows']:
                kind=window.get('forward_kind','prefill')
                if kind=='prefill':
                    assert all(n==0 for n in window['computed']) and window['counts']==window['lengths']
                else:
                    assert two and kind.startswith('decode')
                    index=int(kind[6:]);assert 1<=index<capture_steps
                    assert window['computed']==[n+index-1 for n in window['lengths']] and all(n==1 for n in window['counts'])
                assert len(window['ids'])==(requests if research else 1)
                step=window['step'];base=f'msprobe_rank{rank}/step{step}/rank{rank}/'
                dump=json.loads(z.read(base+'dump.json'));assert dump['task']=='statistics' and dump['level']=='mix'
                construct=json.loads(z.read(base+'construct.json'));assert construct
                nodes=dump['data'];layers={int(m[1]) for n in nodes if (m:=re.search(r'^Module\..*\.layers\.(\d+)\.',n))}
                assert layers==set(range(64)),('FULL_MODEL_LAYER_GAP',rank,step,sorted(layers))
                assert any('logits_processor' in n for n in nodes)
                coverage.append(dict(rank=rank,step=step,stage=window['stage'],forward_kind=kind,request_ids=window['ids'],
                                     prompt_lengths=window['lengths'],nodes=len(nodes),module_nodes=sum(n.startswith('Module.') for n in nodes),layers=64))
            assert sum(s['capture'] for s in data['schedules'])==expected_phases*prefills*capture_steps
            assert all(not s['capture'] for s in data['schedules'] if any(n>l+capture_steps-2 if two else n>0 for n,l in zip(s['computed'],s['lengths'])))
            if two:
                assert sum(w['forward_kind']=='prefill' for w in data['windows'])==expected_phases*prefills
                for index in range(1,capture_steps):assert sum(w['forward_kind']=='decode'+str(index) for w in data['windows'])==expected_phases*prefills
    assert signature(rows['fault'])!=signature(rows['baseline']) if not research else full_signature(rows['fault'])!=full_signature(rows['baseline']), 'FAULT_NO_EFFECT'
    effects_path=HERE/'artifacts'/(a.attempt+'-tensor-effects.json')
    effects=json.loads(effects_path.read_bytes());assert effects['complete']
    consumer_evidence=[]
    if not research:
        for scope in r['scopes']:
            for req in scope['status']['requests']:
                for rank in req['ranks']:
                    consumer_evidence.append(dict(owner_index=scope['owner_index'],rank=rank['rank'],request_id=rank['request_id'],
                        coverage=rank['coverage'],first_sites=rank['sites'][:3],resources=rank.get('resources'),
                        bytes_restored=rank['bytes_restored']))
    else:
        fields=('site','base_shape','view_shape','dtype','format','before_sha256','after_sha256','intended_sha256',
                'changed_elements','injection_enabled','direct_consumer','gate_input_sha256','gate_result_sha256',
                'gate_device_read_completed','consumer_sha256','projection_reads_exact_produced_value',
                'device_consumer_completed','unchanged_base_released_after_consumer')
        for phase in ('fault','fault_repeat'):
            for rank in rows[phase]['ranks']:
                assert rank['alias'] and all(e.get('device_consumer_completed') and e.get('unchanged_base_released_after_consumer') for e in rank['alias'])
                consumer_evidence.append(dict(owner=rank['research_owner'],rank=rank['rank'],calls=len(rank['alias']),
                    changed_calls=sum(e.get('changed_elements',0)>0 for e in rank['alias']),
                    changed_elements=sum(e.get('changed_elements',0) for e in rank['alias']),resources_zero=rank['resources_zero'],
                    first_prefill={k:rank['alias'][0].get(k) for k in fields},
                    first_decode={k:rank['alias'][1].get(k) for k in fields} if two else None))
    fault_steps=[]
    for rank in rows['fault']['ranks']:
        steps=rank['trace']['steps'] if research else rank['steps']
        starts=[0] if research else [sum(len(o['choices'][0]['token_ids']) for o in rows['fault']['outputs'][:i]) for i in range(4)]
        for i,start in enumerate(starts):
            for offset in range(capture_steps):
                stats=steps[start+offset]['logits']
                finite=stats['nan']==stats['positive_inf']==stats['negative_inf']==0
                if r['case']=='under4':assert finite, 'UNDER4_NONFINITE'
                elif r['case']=='39op':assert stats['nan']==stats['elements'], '39OP_NOT_ALL_NAN'
                fault_steps.append(dict(rank=rank['rank'],request_index=None if research else i,request_indices=list(range(requests)) if research else [i],statistics_scope='whole concurrent batch' if research else 'single request',forward_kind='prefill' if offset==0 else 'decode'+str(offset),generation_step=start+offset,logits=stats))
        if research and two:
            first_nonfinite=next((i for i,x in enumerate(steps) if x['logits']['nan'] or x['logits']['positive_inf'] or x['logits']['negative_inf']),None)
            assert first_nonfinite is not None and first_nonfinite<capture_steps,'FIRST_NONFINITE_NOT_CAPTURED'
    cross_rank=[]
    for row in r['runs']:
        steps=[x['trace']['steps'] if research else x['steps'] for x in row['ranks']]
        cross_rank.append(dict(stage=row['stage'],steps_per_rank=[len(x) for x in steps],
             full_logits_equal=[x['logits'] for x in steps[0]]==[x['logits'] for x in steps[1]]))
    result=dict(passed=True,attempt=a.attempt,case=r['case'],report_sha256=hashlib.sha256(raw).hexdigest(),
                observer_transparent_full_hidden_logits=True,accepted_reference_exact=historical_exact,historical_comparison=r.get('historical_comparison'),
                proofs=dict(effect='fault differs from baseline, full raw tensors compared elementwise',recovery='off and health full hashes and bytes equal baseline',transparency='baseline and fault each compare observed/unobserved requests separately'),
                tensor_effects_sha256=hashlib.sha256(effects_path.read_bytes()).hexdigest(),
                product_review=reviewed,coverage=coverage,consumer_evidence=consumer_evidence,fault_forward_logits=fault_steps,
                runtime_identity=r.get('runtime_identity'),cross_rank_full_logits=cross_rank,
                capture_scope=r.get('capture_scope','prefill_only'),capture_steps=capture_steps,decode_steps_captured=sum(x['forward_kind'].startswith('decode') for x in coverage))
    dest=HERE/'artifacts'/(a.attempt+'-review.json');dest.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('product_review','coverage','consumer_evidence','runtime_identity','cross_rank_full_logits')},indent=2))


if __name__=='__main__':main()
