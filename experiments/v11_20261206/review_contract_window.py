"""Independent review of sealed readonly originals; grants no fault binding."""
import collections
import hashlib
import json
import pathlib
import sys
import tarfile

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()

def review(root):
    root=pathlib.Path(root)
    manifests=json.loads((root/'SHA256SUMS.json').read_bytes())
    for name,digest in manifests.items():
        target=(root/name).resolve()
        if not target.is_relative_to(root.resolve()) or sha(target)!=digest:
            raise ValueError('EVIDENCE_FILE_SHA:'+name)
    read=lambda name:json.loads((root/name).read_bytes())
    before,after=read('survey-before.json'),read('survey-after.json')
    state=read('state.json')
    if state['status']!='PASSED' or state['window_closed'] is not True:raise ValueError('WINDOW_NOT_PASSED_OR_CLOSED')
    if before['members']!=[0,1] or after['members']!=[0,1]:raise ValueError('TP2_MEMBER_SET')
    for a,b in zip(before['ranks'],after['ranks']):
        for receipt in (a,b):
            if receipt['sha256']!=fingerprint({k:v for k,v in receipt.items() if k!='sha256'}):raise ValueError('SURVEY_SHA')
        if a['model_capabilities']!=b['model_capabilities']:raise ValueError('MODEL_OR_METHOD_NOT_RESTORED')
    answers=[read(name) for name in ('baseline.json','observed.json','restored.json')]
    if not all(answers[0]['choices']==a['choices'] and answers[0]['usage']==a['usage'] for a in answers):
        raise ValueError('COMPLETION_OR_LOGPROB_NOT_EXACT')
    ranks={r:{'cursor':0,'events':[],'capture_id':None,'schemas':collections.Counter(),'frames':[]} for r in (0,1)}
    for path in sorted(root.glob('capture-page-*.json')):
        page=json.loads(path.read_bytes())
        if sorted(row['rank'] for row in page['ranks'])!=[0,1]:raise ValueError('PAGE_RANK_SET')
        for row in page['ranks']:
            r=ranks[row['rank']]
            if (not row['complete'] or row['truncated'] or row['errors'] or row['active_frames'] or
                row['cursor']!=r['cursor'] or row['sha256']!=fingerprint({k:v for k,v in row.items() if k!='sha256'})):
                raise ValueError('PAGE_INCOMPLETE_OR_SHA')
            if r['capture_id'] is not None and r['capture_id']!=row['capture_id']:raise ValueError('CAPTURE_ID_CHANGED')
            r['capture_id']=row['capture_id'];r['cursor']=row['next_cursor'];r['total']=row['total_events']
            for event in row['events']:
                if event['sequence']!=len(r['events']):raise ValueError('EVENT_SEQUENCE')
                r['events'].append(event)
                if event['kind']=='operator':r['schemas'][event['schema']]+=1
                elif event['kind'] in ('frame_begin','frame_end'):r['frames'].append(event)
    # Recompute complete bindings from the rank records. ca04 incorrectly
    # counted its same-round metadata observation as the entire C23 protocol.
    # Keep sealed originals unchanged and expose the correction separately.
    bindings = before['ranks'][0]['deployment']['bindings']
    complete = sum(all(r['deployment']['bindings'][cid]['status']=='PASS' for r in before['ranks'])
                   for cid in bindings)
    report=dict(status='READONLY_A2_REVIEW_PASSED',source_manifest_sha256=state['source_manifest_sha256'],
                evidence_manifest_sha256=sha(root/'SHA256SUMS.json'),files=len(manifests),elapsed_seconds=state['elapsed_seconds'],
                completions_and_top5_logprobs_exact=True,method_identity_exact=True,qualified=False,injection_allowed=False,
                bindings_passed=complete,reported_bindings_passed=before['bound_contracts'],
                binding_count_correction=('C23 metadata round is partial evidence, not admission/rejection/consumer proof'
                    if complete != before['bound_contracts'] else None),
                total_contracts=38,name_states=before['name_states'],ranks={})
    for rank,row in ranks.items():
        if row['cursor']!=row['total'] or len(row['events'])!=row['total']:raise ValueError('EVENTS_MISSING')
        report['ranks'][rank]=dict(events=row['total'],frames=row['frames'],schemas=dict(row['schemas']),
                                  capture_id=row['capture_id'],truncated=False,errors=[])
    return report

if __name__=='__main__':
    result=review(sys.argv[1]);pathlib.Path(sys.argv[2]).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='ranks'}))
