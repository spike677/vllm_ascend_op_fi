"""Run one selected row on a dedicated, already installed and inspected service."""
import argparse,hashlib,json,os,urllib.request,traceback
from pathlib import Path
from q4_field17 import collect,resolve_workers,crosscheck,require,canonical,digest

def rpc(path,data=None,timeout=300):
    req=urllib.request.Request('http://127.0.0.1:'+str(port)+path,
        data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req,timeout=timeout) as res:return json.loads(res.read() or b'{}')

def identity(container):
    host=collect(container)
    opts=host['launch']
    require(opts['tp']==2 and opts['ep'] is False and opts['eager'] and opts['extension']=='q4_worker17.Field','UNREVIEWED_PROFILE')
    require(opts['model']=='/model' and opts['quantization']=='ascend' and opts['max_len']=='8192','LAUNCH')
    require(opts['max_seqs']==('8' if 10 in plan['rows'] else '1'),'SCHEDULER')
    require(host['matches_blue_artifacts'],'ARTIFACT_REVIEW_REQUIRED')
    require(opts['port']==str(port) and opts['host']=='127.0.0.1','SERVER_ENDPOINT')
    workers=resolve_workers(host,rpc('/collective_rpc',dict(method='field_identity17',args=[],timeout=90),120)['results'])
    require(all(str(w['max_seqs'])==opts['max_seqs'] for w in workers),'MAX_SEQS')
    facts=dict(host=host,workers=workers,profile=plan['rows'],input_sha256=digest(Path('checksums.json').read_bytes()))
    crosscheck(host,workers,facts)
    return facts

def run():
    global port,plan
    parser=argparse.ArgumentParser()
    parser.add_argument('container')
    parser.add_argument('port',type=int)
    parser.add_argument('--row',type=int)
    parser.add_argument('--reviewed-sha')
    args=parser.parse_args()
    require(__debug__ and 1024<=args.port<65536,'INTERPRETER_OR_PORT')
    port=args.port
    sums=json.loads(Path('checksums.json').read_bytes())
    for f,h in sums.items():
        require(Path(f).name==f and digest(Path(f).read_bytes())==h,'BYTES:'+f)
    plan=json.loads(Path('qkv-site.json').read_bytes())
    facts=identity(args.container)
    fp=digest(canonical(facts))
    if args.row is None:
        with Path('field.json').open('x') as out:json.dump(facts,out,indent=2)
        print('REVIEW_IDENTITY',fp)
        return
    require(args.row in plan['rows'],'NOT_IN_PLAN')
    approved=json.loads(Path('field.json').read_bytes())
    require(digest(canonical(approved))==args.reviewed_sha and facts==approved,'REVIEW_OR_IDENTITY')
    crosscheck(facts['host'],facts['workers'],approved)
    out=Path('row-'+str(args.row))
    out.mkdir()
    def save(k,v):
        require(Path(k).name==k,'INVALID_KEY')
        if k=='state':
            with (out/'history.jsonl').open('a') as s:s.write(json.dumps(v)+'\n')
            return
        with (out/(k+'.json')).open('x') as s:json.dump(v,s,ensure_ascii=False,indent=2)
    def call(path,data=None,timeout=300):
        if path=='/collective_rpc':
            require(data['method']=='qkv17','RPC')
            data=dict(data,method='field_trial17',args=data['args']+[facts['workers']])
        return rpc(path,data,timeout)
    try:
        import series
        series.name='field-'+fp[:16]
        series.call=call
        series.save=save
        series.selected=args.row
        series.run()
        refusal=out/(str(args.row)+'-refusal.json')
        if refusal.is_file():
            reason=json.loads(refusal.read_bytes())
            errors=[(w['rank'],str(w['error']).strip().splitlines()[-1]) for w in reason['details'] if w.get('error')]
            raise ValueError(('ROW_REFUSED',reason.get('phase','preflight'),errors))
        for phase in ('observe','inject'):
            key=str(args.row)+'-'+phase
            def read(s):return json.loads((out/(key+s+'.json')).read_bytes())
            require(read('-comparison')['hit'],'EVIDENCE_MISSING')
            require(all(w['idle'] and not w.get('error') for w in read('-audit')),'FINAL_AUDIT')
        end=rpc('/collective_rpc',dict(method='field_identity17',args=[],timeout=90),120)
        crosscheck(facts['host'],resolve_workers(facts['host'],end['results']),approved)
        save('result',dict(complete=True,qualification_granted=False,reviewed_sha=fp))
        print('REVIEW_REQUIRED',out)
    except Exception:
        save('failure',dict(traceback=traceback.format_exc(),action='ISOLATE_DEDICATED_INSTANCE_AND_CHECK_AUDIT'))
        raise
    finally:
        fields={p.name:digest(p.read_bytes()) for p in out.iterdir() if p.is_file()}
        save('SHA256SUMS',fields)
if __name__=='__main__':run()
