"""Verify screenshot supplement against its frozen base and original responses."""
import argparse,hashlib,json,zipfile

def sha(raw):return hashlib.sha256(raw).hexdigest()
def answer(response):
    return [(c['index'],c.get('text',c.get('message',{}).get('content')),c.get('token_ids'),c.get('finish_reason'))
            for c in sorted(response.get('choices',[]),key=lambda c:c['index'])]

def verify(supplement,base):
    with zipfile.ZipFile(supplement) as z,zipfile.ZipFile(base) as original:
        names=z.namelist();assert len(names)==len(set(names))
        assert all(not n.startswith('/') and '..' not in n.split('/') for n in names)
        manifest=json.loads(z.read('manifest.json'))
        assert set(names)==set(manifest)|{'manifest.json','SHA256SUMS'}
        for n,digest in manifest.items():assert sha(z.read(n))==digest,n
        sums=dict((n,h) for h,n in (line.split('  ',1) for line in z.read('SHA256SUMS').decode().splitlines()))
        assert sums==dict(manifest,**{'manifest.json':sha(z.read('manifest.json'))})
        base_info=json.loads(z.read('base-release.json'));assert sha(open(base,'rb').read())==base_info['zip_sha256']
        native=json.loads(original.read('checks/final-no-device.json'))['native']
        for name,digest in native.items():assert sha(z.read('native/'+name))==digest,name
        byteproof=json.loads(z.read('checks/c22-final-byte-comparison.json'))
        assert byteproof['source_manifest_sha256']==base_info['source_manifest_sha256'] and byteproof['files']==93
        assert byteproof['status']=='IDENTICAL' and all(r['expected_sha256']==r['actual_sha256'] for r in byteproof['rows'])
        ready=json.loads(z.read('screenshot-ready.json'));rows=ready['items']
        assert ready['status']=='READY' and len(rows)==65 and len({r['name'] for r in rows})==65
        originals={r['name']:r for r in json.loads(original.read('screenshot-ready.json'))['items']}
        added=[]
        for row in rows:
            assert row['status']=='PASSED' and row['qualification_granted'] is False
            evidence=z.read(row['review_path']);assert sha(evidence)==row['review_sha256']
            review=json.loads(evidence);assert review['status']=='PASSED' and review['measurement_enabled'] is False
            assert review['source_manifest_sha256']==row['tested_source_manifest_sha256']
            if row['evidence_bundle']=='frozen_rc1':
                previous=originals[row['name']]
                assert all(row[k]==v for k,v in previous.items())
                assert evidence==original.read(row['review_path'])
                for suffix in ('','-4','-8'):
                    name='requests/'+row['name']+suffix+'.json';assert z.read(name)==original.read(name)
                continue
            added.append(row['name']);assert row['tested_source_manifest_sha256']==base_info['source_manifest_sha256']
            full=z.read(row['full_review_path']);assert sha(full)==row['full_review_sha256']
            full=json.loads(full);assert full['status']=='PASSED' and full['source_manifest_sha256']==base_info['source_manifest_sha256']
            assert len(full['checks'])==16 and all(c['restored'] for c in full['checks'])
            for proof in (review,full):
                assert {r['rank'] for r in proof['audit']}=={0,1}
                assert all(r['clean'] and not r['recovery_required'] for r in proof['audit'])
            assert review['real_consumer_counts_valid'] and review['answer_recovery_exact'] and review['baseline_repeat_exact']
            fullprefix='originals/'+row['source_window']+'/'+row['full_original_folder']+'/'
            fullstages={stage:json.loads(z.read(fullprefix+stage+'/summary.json')) for stage in ('baseline','fault','restored')}
            assert all(len(records)==16 for records in fullstages.values())
            for stage,records in fullstages.items():
                for record in records:
                    assert {h['rank'] for h in record['hashes']}=={0,1}
                    assert all(h['steps'] for h in record['hashes'])
            warm=json.loads(z.read(fullprefix+'uninjected-stability/review.json'))
            assert warm['no_injection'] and not warm['cold']['nonfinite']
            assert len(warm['repeats'])==2 and not any(r['nonfinite'] for r in warm['repeats'])
            assert warm['repeats'][0]['hashes']==warm['repeats'][1]['hashes'] and warm['repeats'][0]['choices']==warm['repeats'][1]['choices']
            for baseline,actual in zip(fullstages['baseline'],fullstages['restored']):
                assert baseline['hashes']==actual['hashes'] and baseline['choices']==actual['choices']
            query=json.loads(z.read(fullprefix+'query.json'))['response']
            assert {r['rank'] for r in query['ranks']}=={0,1}
            for rank in query['ranks']:
                assert rank['ok'] and rank['value']['targets']
                assert all(t['applied']>0 and t['consumed']>0 and t['failed']==0 for t in rank['value']['targets'])
            if row['profile']=='b8':
                frames=json.loads(z.read(fullprefix+'fault/batch-frame-review.json'))
                assert len(frames)==2 and all(f['status']=='SCHEDULER_JOIN_PASSED' and len(f['requests'])==8 and f['max_actual_batch']>1 for f in frames)
            prefix='originals/'+row['source_window']+'/'+row['original_folder']+'/'
            effects={}
            for count in (4,8):
                name='requests/'+row['name']+'-'+str(count)+'.json';raw=z.read(name)
                assert sha(raw)==row['sequence_sha256'][str(count)];body=json.loads(raw)
                assert body['max_tokens']==count and body['seed']==42
                filename=(str(count) if row['profile']=='b8' else '0-'+str(count))+'.json'
                data={stage:json.loads(z.read(prefix+stage+'/'+filename)) for stage in ('baseline','fault','restored')}
                for stage,record in data.items():
                    request=dict(record['request']);request.pop('request_id',None);assert request==body
                assert answer(data['baseline']['response'])==answer(data['restored']['response'])
                if row['profile']=='b8':assert len(body['prompt'])==8
                if row['profile']=='vision':assert row['endpoint']=='/v1/chat/completions' and body['messages']
                effects[count]=data['fault']['response'].get('status')=='NONFINITE_RESULT' or answer(data['fault']['response'])!=answer(data['baseline']['response'])
            assert effects[row['screenshot_max_tokens']]
            assert sha(z.read('requests/'+row['name']+'.json'))==row['request_sha256']==row['sequence_sha256'][str(row['screenshot_max_tokens'])]
        assert len(added)==9
        return dict(status='PASSED',ready_count=65,newly_verified=added,base_zip_sha256=base_info['zip_sha256'],supplement_zip_sha256=sha(open(supplement,'rb').read()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('supplement');p.add_argument('--base',required=True);a=p.parse_args();print(json.dumps(verify(a.supplement,a.base),ensure_ascii=False))
