"""Record special-profile evidence and gaps without turning failure into qualification."""
import argparse,hashlib,json,tarfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r2-product-20261204'

def load(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def archived_requests(root,review):
    archive=review['closures'][0]['archive']
    path=root/'service'/archive['path'].split('/service/',1)[1]
    assert sha(path)==archive['sha256']
    result={0:[],1:[]}
    with tarfile.open(path) as tf:
        for rank in result:
            parts=sorted((m for m in tf.getmembers() if m.name.endswith('.jsonl.part') and m.name.startswith(f'rank-{rank}/')),key=lambda m:m.name)
            pending=b''
            for part in parts:
                lines=(pending+tf.extractfile(part).read()).split(b'\n');pending=lines.pop()
                for line in lines:
                    if not line:continue
                    row=json.loads(line)
                    if 'evidence' in row:result[rank].append(row['evidence'])
            assert not pending,'TRUNCATED_RANK_EVIDENCE_RECORD'
    return result

def batch_proof(root,review,response,request):
    capture=load(root/'service/batch-canary-capture.json')
    assert capture['protocol']=='SERIAL_B1_IN_FIXED_ORDER'
    tokens=[[r['tokens'] for r in rank] for rank in capture['ranks']]
    assert len(tokens)==2 and len(tokens[0])==8 and tokens[0]==tokens[1]
    assert capture['prompts']==request['prompt'],'BUSINESS_PROMPTS_DIFFER_FROM_ACTUAL_TOKEN_CAPTURE'
    digests=[hashlib.sha256(json.dumps(t,sort_keys=True,separators=(',',':')).encode()).hexdigest() for t in tokens[0]]
    calls=[json.loads(line) for line in (root/'service/product-calls.jsonl').read_text().splitlines()]
    closed=next(c['response']['recovery'] for c in calls if c['request'].get('action')=='disable')
    # The bounded host intentionally exports the verified recovery result, not
    # its full transient warmup observations. Do not invent a per-round trace.
    assert closed['recovery']['canary_exact'] is True
    assert sorted(r['rank'] for r in closed['ranks'])==[0,1]
    canary=dict(captured_prompt_sha256_in_order=digests,ranks_identical=True,
        serial_b1_contract='product_batch.py rejects non-B1 or wrong prompt order before injection',
        recovery_canary_exact=True,raw_warmup_schedule_retained=False,
        proof_boundary='Actual captured tokens plus successful strict Worker canary gate and exact recovery; no raw per-round schedule claim')
    records=archived_requests(root,review);ranks=[]
    for rank,rows in records.items():
        assert len(rows)==8 and all(r['completed'] and r['bytes_restored'] and r['coverage']['failed']==0 for r in rows)
        unique={};mapping=[]
        for row in rows:
            choice_index=digests.index(row['prompt_sha256'])
            assert row['request_id'].startswith(response['id']+'-'+str(choice_index)+'-'),'RESPONSE_TO_SCHEDULER_ID_MISMATCH'
            assert row['coverage_unit']=='REQUEST_PARTICIPATION_IN_ACTUAL_BATCH_CALLS'
            for frame in row['frames']:
                previous=unique.setdefault(frame['index'],frame);assert previous==frame
                assert row['request_id'] in frame['request_ids']
                assert set(frame['request_ids'])==set(frame['scheduled_counts'])
            mapping.append(dict(choice_index=choice_index,request_id=row['request_id'],external_request_id=row.get('external_request_id'),prompt_sha256=row['prompt_sha256'],frames=[f['index'] for f in row['frames']],coverage=row['coverage'],changed_elements=row['changed_elements']))
        assert sorted(r['choice_index'] for r in mapping)==list(range(8))
        eligible=[f for f in unique.values() if f['eligible']]
        assert eligible and any(len(f['request_ids'])>=2 for f in eligible)
        assert all(f['coverage']['applied']==f['coverage']['consumed']==f['coverage']['restored']>0 and f['coverage']['failed']==0 for f in eligible)
        ranks.append(dict(rank=rank,requests=mapping,unique_frames=sorted(unique.values(),key=lambda f:f['index']),unique_eligible_frames=len(eligible),
            unique_frame_counts={k:sum(f['coverage'][k] for f in unique.values()) for k in rows[0]['coverage']},
            unique_frame_changed_elements=sum(f['changed_elements'] for f in unique.values()),
            request_participation_counts={k:sum(r['coverage'][k] for r in rows) for k in rows[0]['coverage']}))
    assert [{k:r[k] for k in ('request_id','external_request_id','prompt_sha256','frames')} for r in ranks[0]['requests']]==[{k:r[k] for k in ('request_id','external_request_id','prompt_sha256','frames')} for r in ranks[1]['requests']]
    return dict(canary_capture_sha256=sha(root/'service/batch-canary-capture.json'),canary=canary,ranks=ranks,response_id=response['id'])

def build(names=None):
    windows=[]
    for name,row in zip(names or ['batch-fixed-final','8k-batchfixed-final','comm-bf'],(10,6,38)):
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
            else:item['batch_proof']=batch_proof(root,review,phases['fault'],request)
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
                item['changed_elements_by_rank']={str(rank):sum(r['changed_elements'] for r in rows) for rank,rows in archived_requests(root,review).items()}
        if review['status']=='PASSED':
            item['rank_counts']=review['closures'][0]['ranks'];item['audit_zero']=review['rows'][0]['audit_zero'];item['health_text_exact']=review['rows'][0]['health_text_exact']
        item['status']='PASSED' if review['status']=='PASSED' and not item['gaps'] else 'FAILED_OR_EVIDENCE_INCOMPLETE'
        windows.append(item)
    result=dict(windows=windows,scope='A2 final r2 special windows; B8 must pass after approved wiring fix; no new qualification granted')
    (DOC/'special-profiles-evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    print(json.dumps([dict(row=w['row'],status=w.get('status','FAILED_OR_EVIDENCE_INCOMPLETE'),gaps=w['gaps']) for w in windows]))
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--windows',nargs=3);build(parser.parse_args().windows)
