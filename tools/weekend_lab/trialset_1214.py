"""Freeze a plan from a prior read-only run. Recompute against this process before arming."""
from discovery_1214 import make,launch,D,pack,sys,json
from v4_1214 import OUT,BASE,ROOT,sha
import runpy
TRIALS="""    from positions_v4p1 import match
    recipes=json.loads(Path('recipes.json').read_bytes())
    decisions=match(recipes,facts,2)
    save('decisions',decisions)
    frozen=json.loads(Path('frozen.json').read_bytes())
    assert decisions==frozen
    trial=[(k,v['selected']) for k,v in decisions.items() if v['candidate']]
    allowed=json.loads(Path('subset.json').read_bytes())
    if allowed:trial=[x for x in trial if x[0] in allowed]
    assert trial
    def control14(action):
        rows=rpc('position14',action,n,k)
        save(n+'-'+action,rows)
        assert {(r['pid'],r['rank']) for r in rows}=={(r['pid'],r['rank']) for r in facts}
        return rows
    for n,k in trial:
        save('state',dict(phase=n,site=k))
        assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
        opened=control14('arm')
        error=[r['error'] for r in opened if 'error' in r]
        fault=None
        if not error:
            assert call('/resume',{})['status']=='resumed'
            try:fault=generate(n+'-fault')
            except Exception:
                error.append(traceback.format_exc()[-650:])
            assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
        proof=control14('close')
        assert all(r.get('restored') for r in proof),proof
        assert call('/resume',{})['status']=='resumed'
        after=generate(n+'-restored')
        save(n+'-outcome',dict(error=error,baseline=before,fault=fault,after=after))
        assert before==after
        call('/health')
    challenges=json.loads(Path('challenge.json').read_bytes())
    assert sorted(challenges)==sorted(k for k,v in decisions.items() if not v['candidate'])
    assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
    ready=rpc('challenge14','prepare','',0)
    save('challenge-prepare',ready)
    assert not any('error' in v for v in ready),ready
    for generation,n in enumerate(challenges,1):
        save('state',dict(phase='challenge',name=n))
        opened=rpc('challenge14','arm',n,generation)
        save(n+'-challenge-arm',opened)
        fault=None
        if all(w.get('opened') for w in opened):
            assert call('/resume',{})['status']=='resumed'
            fault=generate(n+'-challenge-fault')
            assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
        close=rpc('challenge14','close',n,generation)
        save(n+'-challenge-close',close)
        assert not any('error' in v for v in opened+close)
        for w in close:
            assert not any(w['audit'][k] for k in ('owner','recovery_required','kv_leases','snapshots','pending','native_regions','method_pins'))
        if fault is not None:
            assert call('/resume',{})['status']=='resumed'
            assert before==generate(n+'-challenge-restored')
            assert call('/pause?mode=wait&clear_cache=false',{})['status']=='paused'
    assert call('/resume',{})['status']=='resumed'
    assert before==generate('after-challenges')
    call('/health')
"""
def plan(model,source):
    from positions_v4p1 import match
    p=BASE/('dcat-blue-1214-'+model+'-'+source)
    sums=json.loads((p/'SHA256SUMS.json').read_bytes())
    for f,h in sums.items():assert sha((p/f).read_bytes())==h,f
    assert json.loads((p/'state.json').read_bytes())['phase']=='FINISHED'
    facts=json.loads((p/'census14-end.json').read_bytes())
    recipes=runpy.run_path(str(ROOT/'fault_injection/b3/entry_contract_catalog.py'))['REGISTRY']['recipes']
    assert len(recipes)==67 and all(r['family']==model and r['detached'] for r in facts)
    return recipes,match(recipes,facts,2),p
def trial(model,rev,source,subset=()):
    recipes,decisions,p=plan(model,source)
    name,files=make(model,rev,TRIALS,'position_worker.Experiment')
    # The controller verifies this exact image ID before docker run. Pass it to
    # Runtime as well so closed trials cannot fail solely on absent provenance.
    args=json.loads(files['launch.json'])
    image=args[args.index('--entrypoint')+2]
    assert image.startswith('sha256:') and len(image)==71
    files['launch.sh']=b'export DCAT_IMAGE_DIGEST='+image.encode()+b'\n'+files['launch.sh']
    from freeze_positions import verify,ROOT as FROZEN
    verify()
    files['challenge.json']=pack(json.loads((FROZEN/(model+'.json')).read_bytes())['sample'])
    for f in ('position_worker.py','positions_v4p1.py','address_ranges.py'):files[f]=(D/f).read_bytes()
    files.update({'recipes.json':pack(recipes),'frozen.json':pack(decisions),'subset.json':pack(subset)})
    for f in ('config.json','quant_model_description.json','discover_worker.py'):
        assert files[f]==(p/f).read_bytes()
    summary=dict(discovery=sha((p/'SHA256SUMS.json').read_bytes()),matcher=sha(files['positions_v4p1.py']),
                 registry=sha(files['recipes.json']),frozen_sha256=sha(files['frozen.json']),
                 rows={k:dict((a,b) for a,b in v.items() if a!='sites') for k,v in decisions.items()})
    target=OUT/(name+'-selection.json')
    assert not target.exists() or target.read_bytes()==pack(summary)
    target.write_bytes(pack(summary))
    return name,files
if __name__=='__main__':
    model,rev=sys.argv[1:3]
    source={'v4':'discovery-r2','v41':'discovery-r2'}[model]
    launch(*trial(model,rev,source))
