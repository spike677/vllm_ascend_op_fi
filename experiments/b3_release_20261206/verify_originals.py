"""Verify immutable queue checkpoints and recompute daily reviews from originals."""
import argparse,hashlib,json,sys,tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'b3_full_20261205'))
from daily_formal_review import review


def verify(archive):
    hashes,docs={},{}
    with tarfile.open(archive,'r|gz') as ar:
        for member in ar:
            if not member.isfile():continue
            raw=ar.extractfile(member).read();hashes[member.name]=hashlib.sha256(raw).hexdigest()
            if member.name.endswith(('queue-state.json','summary.json','review.json','query.json','audit.json','daily-selected-plan.json')):
                docs[member.name]=json.loads(raw)
    checked=0;queues=[]
    for name,ledger in docs.items():
        if not name.endswith('/queue-state.json'):continue
        parent=name.rsplit('/',1)[0]
        for item in ledger['items'].values():
            assert item['status']=='COMPLETE'
            for relative,h in item['files'].items():assert hashes[parent+'/'+relative]==h;checked+=1
        queues.append(dict(path=name,items=len(ledger['items']),source_manifest_sha256=ledger['source_manifest_sha256']))
    daily=[]
    for name,plan in docs.items():
        if not name.endswith('/daily-selected-plan.json'):continue
        root=name.rsplit('/',1)[0]
        for item in plan['items']:
            folder=root+'/'+plan['output']+'/'+item['name'].replace('.','_')
            stages=[docs[folder+'/'+s+'/summary.json'] for s in ('baseline','baseline-repeat','fault','restored')]
            result=review(*stages,docs[folder+'/query.json']['response'],docs[folder+'/audit.json']['response'],plan['members'])
            original=docs[folder+'/review.json']
            assert result['status']=='PASSED' and all(original[k]==v for k,v in result.items())
            assert original['source_manifest_sha256']==plan['source_manifest_sha256']
            daily.append(item['name'])
    return dict(status='PASSED',archive_sha256=hashlib.sha256(Path(archive).read_bytes()).hexdigest(),queues=queues,
                checkpoint_file_hashes_verified=checked,recomputed_daily_items=daily)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('output');a=p.parse_args();r=verify(a.archive)
    Path(a.output).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
