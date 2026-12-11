"""Review actual shared-DQ producer and both QMM consumers from role originals."""
import argparse,json,hashlib
from pathlib import Path

def review(reply,members,*,injection_only=False):
    recovered=reply['exit_code']==0 and reply['recovery_proven'] and not reply['recovery_required']
    assert injection_only or recovered,'ROLE_FAILED'
    assert reply['inject'].get('exit_code',0)==0,'INJECTION_FAILED'
    rows=reply['inject']['ranks'];assert sorted(r['rank'] for r in rows)==sorted(members),'RANK_SET'
    result=[]
    for row in rows:
        assert row['ok'];value=row['value'];paths=value['execution_paths'];events=paths['events']
        assert paths['events_total']==len(events),'SHARED_EVIDENCE_TRUNCATED'
        produced={};consumed={}
        for e in events:
            if e['kind'] not in ('shared_prepared_produced','shared_prepared_consumed'):continue
            key=(e['owner'],e['generation'],e['frame'],e['producer'])
            if e['kind']=='shared_prepared_produced':
                assert key not in produced,'REPEATED_PRODUCER';produced[key]=e
            else:consumed.setdefault(key,[]).append(e)
        assert produced and set(produced)==set(consumed),'SHARED_PRODUCER_CONSUMER_JOIN'
        counts={};producer_sites=set()
        for key,producer in produced.items():
            actual=consumed[key];expected=producer['consumers'];producer_sites.add(key[-1])
            assert len(expected)==2 and len(set(expected))==2,'TWO_DECLARED_CONSUMERS'
            assert sorted(e['consumer'] for e in actual)==sorted(expected),'BOTH_CONSUMERS_REQUIRED'
            assert sum(e['complete'] is True for e in actual)==1,'SHARED_COMPLETION'
            complete=next(e for e in actual if e['complete'])
            assert complete['consumers']=={s:1 for s in expected},'ONE_NUMERIC_READER_EACH'
            for e in actual:
                assert 0<e['rows']<=producer['rows'],'ROW_PREFIX_RANGE'
                counts[e['consumer']]=counts.get(e['consumer'],0)+1
        targets={t['name']:t for t in value['targets']}
        for site,count in counts.items():
            assert targets[site]['failed']==0 and targets[site]['applied']>=count and targets[site]['consumed']>=count,'SHARED_TARGET_COUNTS'
            prepared=paths['quant_paths'][site]['Prepared']
            assert prepared['calls']==prepared['applied']==prepared['consumed']==count and prepared['failed']==0,'PREPARED_REAL_READER_COUNTS'
        assert value['audit']['pending']==0,'SHARED_LEDGER_NOT_DRAINED'
        result.append(dict(rank=row['rank'],producers=len(producer_sites),shared_packets=len(produced),consumer_calls=sum(counts.values()),sites=counts))
    return dict(status='PASSED' if recovered else 'INJECTION_PROVEN_RECOVERY_UNPROVEN',ranks=result,
        recovery_proven=recovered,scope='source-pinned shared full/prefix packet; one production, two actual QMMs; same owner/generation/frame',qualification_granted=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('receipt');p.add_argument('workers');p.add_argument('output');p.add_argument('--injection-only',action='store_true');a=p.parse_args()
    receipt=Path(a.receipt);workers=json.loads(Path(a.workers).read_bytes())
    members=workers[0]['value']['members']
    assert sorted(r['rank'] for r in workers)==sorted(members) and all(r['ok'] and r['value']['members']==members for r in workers)
    result=review(json.loads(receipt.read_bytes()),members,injection_only=a.injection_only);result['receipt_sha256']=hashlib.sha256(receipt.read_bytes()).hexdigest()
    Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
