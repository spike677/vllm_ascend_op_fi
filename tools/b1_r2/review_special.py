"""Record special-profile evidence and gaps without turning failure into qualification."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r2-product-20261204'

def load(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build():
    windows=[]
    for name,row in [('batch-special-final',10),('8k-special-final',6),('communication-special-final',38)]:
        folder=ROOT/'.codex-tmp/b1-r2'/(name+'-originals');root=folder/'replay'
        if not (folder/'collection.json').exists():continue
        collection=load(folder/'collection.json');assert sha(folder/'originals.tar.gz')==collection['archive_sha256']
        summary=load(root/'summary.json');assert summary['isolation_removed']
        review=load(DOC/(name+'-review.json'))
        item=dict(window=name,row=row,profile=summary['job']['profile'],window_status=summary['status'],
                  review_status=review['status'],root=collection['root'],archive_sha256=collection['archive_sha256'],
                  optional_wheel_sha256=review['optional_wheel_sha256'],measurement='本 profile 不提供 NLL/PPL 测量',
                  original_manifest_sha256=sha(folder/'collection.json'),gaps=[],requests=[])
        directory=next(root.glob(f'row-{row}-*'),None)
        if directory is None:
            item['gaps'].append('NO_DEMONSTRATION_STARTED');item['error']=summary.get('error');windows.append(item);continue
        run=load(directory/'run.json');request=load(directory/'request.json')
        item.update(request_sha256=sha(directory/'request.json'),request=request,
                    steps=[dict(label=r['label'],exit_code=r['exit_code'],seconds=r['seconds']) for r in run['commands']])
        for command in run['commands']:
            if command['exit_code'] and (directory/(command['label']+'.stdout')).exists():
                try:item['refusal']=load(directory/(command['label']+'.stdout'))
                except json.JSONDecodeError:pass
        phases={}
        for phase in ('baseline','fault','health'):
            p=directory/(phase+'.response.json')
            if p.exists():
                response=load(p);phases[phase]=response
                item.setdefault('responses',{})[phase]=dict(sha256=sha(p),usage=response.get('usage'),choices=response.get('choices'))
            else:item['gaps'].append('MISSING_'+phase.upper()+'_RESPONSE')
        expected=8 if row==10 else 1
        for response in phases.values():assert sorted(c['index'] for c in response['choices'])==list(range(expected))
        for index in range(expected):
            values={phase:next(c for c in response['choices'] if c['index']==index)['text'] for phase,response in phases.items()}
            item['requests'].append(dict(index=index,answers=values,fault_changed=values.get('fault')!=values['baseline'] if 'fault' in values and 'baseline' in values else None,
                                         health_exact=values.get('health')==values['baseline'] if 'health' in values and 'baseline' in values else None))
        if row==10:
            assert isinstance(request['prompt'],list) and len(request['prompt'])==8 and all(isinstance(x,str) for x in request['prompt'])
            item['submission']='one HTTP request with eight prompts; not eight sequential calls'
            item['counting_unit']='REQUEST_PARTICIPATION_IN_ACTUAL_BATCH_CALLS; unique batch frames are a separate quantity'
            if review['status']!='PASSED':item['gaps'].append('FAULT_BATCH_FRAME_NOT_OBSERVED_BECAUSE_ATTACH_REFUSED')
            else:item['gaps'].append('BATCH_FRAME_REVIEW_REQUIRED')
        if row==6:
            assert len(request['prompt'])==4608 and all(type(x)is int for x in request['prompt'])
            item['input_token_id_count']=4608
            for phase,response in phases.items():assert response['usage']['prompt_tokens']==4608,('SERVER_PROMPT_TOKEN_COUNT',phase)
            proof=root/'tokenizer-proof.json'
            if proof.exists():item['tokenizer']=load(proof);item['tokenizer_proof_sha256']=sha(proof)
            else:item['gaps'].append('TOKENIZER_PROOF_MISSING')
            ranks=[]
            for rank in (0,1):
                path=root/'row6-evidence'/f'row6-rank{rank}.jsonl'
                if not path.exists():item['gaps'].append('RANK_'+str(rank)+'_POSITION_EVENTS_MISSING');continue
                events=[e for line in path.read_text().splitlines() for e in json.loads(line)['events']]
                hits=[e for e in events if e['applied']]
                assert hits and all(e['threshold']==4096 and e['max_position']>=4096 and e['selected_position_count']>0 and e['within_threshold_exact'] and e['consumed'] and e['restored'] and e['before_sha256']==e['restored_sha256'] for e in hits)
                ranks.append(dict(rank=rank,event_file_sha256=sha(path),observed=len(events),applied=len(hits),changed=sum(e['changed'] for e in hits),changed_elements=sum(e['changed_elements'] for e in hits),max_position=max(e['max_position'] for e in events),consumer_operators=sorted({e['consumer_operator'] for e in hits})))
            item['position_proofs']=ranks
        if row==38:
            assert request['max_tokens']==16 and isinstance(request['prompt'],str)
            item['requested_generation_tokens']=16
        if review['status']=='PASSED':
            item['rank_counts']=review['closures'][0]['ranks'];item['audit_zero']=review['rows'][0]['audit_zero'];item['health_text_exact']=review['rows'][0]['health_text_exact']
        item['status']='PASSED' if review['status']=='PASSED' and not item['gaps'] else 'FAILED_OR_EVIDENCE_INCOMPLETE'
        windows.append(item)
    result=dict(windows=windows,scope='A2 final r2 special windows; failures explicitly allowed by owner release gate; no qualification granted')
    (DOC/'special-profiles-evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps([dict(row=w['row'],status=w.get('status','FAILED_OR_EVIDENCE_INCOMPLETE'),gaps=w['gaps']) for w in windows]))
    return result

if __name__=='__main__':build()
