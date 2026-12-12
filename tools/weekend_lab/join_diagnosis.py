"""Cross-check both rank journals without converting unverified trials to passes."""
from archive import BASE,sha,json
from independent_weekend_matrix import P

def inspect_trace(folder):
    files=json.loads((folder/'SHA256SUMS.json').read_bytes())
    result={}
    for rank in (0,1):
        f=folder/f'request-join-{rank}.jsonl'
        if not f.exists():return None
        assert sha(f.read_bytes())==files[f.name]
        records=list(map(json.loads,f.read_bytes().splitlines()))
        out=[]
        for r in records:
            assert r['rank']==rank
            if r['action']!='evidence':continue
            req=r['requested']
            assert r['success'] and req and r['measurement']
            assert len(r['scheduled'])==1 and r['scheduled'][0].startswith(req+'-')
            if r['returned']:assert r['returned']==r['scheduled']
            out.append(dict(sequence=r['sequence'],owner=r['owner'],request_sha256=sha(req.encode()),
                phase=req.split('-')[2],stored_keys=len(r['recent']),returned_keys=len(r['returned'])))
        result[str(rank)]=dict(journal_sha256=files[f.name],evidence=out)
    assert result['0']['evidence']==result['1']['evidence']
    return result

if __name__=='__main__':
    result={}
    for folder in BASE.glob('dcat-blue-*-qwen4-1212-t3'):
        data=inspect_trace(folder)
        if data is not None:
            result[folder.name]=data
            entries=data['0']['evidence']
            print(folder.name,len(entries),[(e['phase'],e['sequence']) for e in entries if not e['returned_keys']])
    (P/'request-join-review.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())

