"""Test-only authority for two private, bounded, pre-authorized blue TP2 cases.

Never imported by the product. There is no production grant generator.
"""
import hashlib
import json
import os
from pathlib import Path
import time

WHEEL='38d1a5c668280a45f3b9f8bd865415cdb68054fa802167e2796e77da12cbd611'
PERMIT=Path('/tmp/dcatpfi/projection-trial.json')
Q4=('sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7',
    'cac49aa8fbd2fbfb520a6346bba150b469100e5261bd783b82bff72afeae3e3d',
    'language_model.model.layers.3.self_attn.qkv_proj')
V41=('sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1',
     {'config.json':'5513c7f49b4bc3d5bb51619171e3ba710a71532a5cf7084b3c7ca6df6af656da',
      'quant_model_description.json':'09fe943ab18c0bef32d3795e2d7359ae7fab5285f0ad83cf2de2b99fc1c55afa'},
     'language_model.model.layers.1.self_attn.indexer.wq_b')
SHARED='b3.row10.batch_scale_crowding'
LOAD_TARGETS=frozenset((SHARED,'b3.row10.scale_overestimate','b3.row21.weight_scale_corruption'))
REVIEWED=frozenset((SHARED,'b3.row20.input_buffer_swap','b3.row11.activation_requant',
                    'b3.row37.rounding_bias','b3.row9.quant_saturation','b3.row10.scale_overestimate',
                    'b3.row31.scale_transfer_corruption','b3.row2.weight_requant',
                    'b3.row21.weight_scale_corruption'))


def require(test,reason):
    if not test:
        raise ValueError(reason)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def hex_id(value,size=64):
    return isinstance(value,str) and len(value)==size and all(c in '0123456789abcdef' for c in value)


def plan(discovery,begin,build,profile):
    load=profile['operation']=='admission-load' and profile['model']=='q4'
    require(build['sha256']==WHEEL and (profile['operation']=='admission' or load) and
            profile['model'] in ('q4','v41'), 'NOT_THIS_EXPERIMENT')
    v41=profile['model']=='v41'
    pin,model,site=V41 if v41 else Q4
    require(begin['image']==pin and begin['model']==model and begin['devices_used'] is True and
            begin['phase']=='RUNNING' and begin['qualification_granted'] is False,'ISOLATED_SCOPE')
    require(discovery['exit_code']==0 and discovery['active_key'] is None and
            not discovery['qualification_granted'] and not discovery['inflight'],'DISCOVERY_IDLE')
    rows=discovery['identity']
    require([r['rank'] for r in rows]==[0,1] and len({r['boot'] for r in rows})==2,'EXPECTED_TP2')
    for r in rows:
        require(r['tp']==[0,1] and r['ep']==([0,1] if v41 else None)
                and r['profile']==('v41-tp2-ep2' if v41 else 'q4-tp2') and r['plugin']
                and r['eager'] and not r['measure'] and r['hardware']=='Ascend910B4'
                and r['capacity']==(1 if v41 else 8) and r['async_scheduling']==(not v41)
                and r['prefix']==(not v41) and hex_id(r['boot'],32),'UNREVIEWED_GROUP')
    boots={str(r['rank']):r['boot'] for r in rows}
    require(set(discovery['sites'])==REVIEWED,'UNREVIEWED_CONTRACT')
    targets={}
    for name,s in discovery['sites'].items():
        group=s['discovery']
        require(set(group)==set(boots) and 'reason' in s,'MISSING_DISCOVERY')
        if name==SHARED and v41:
            require(all('SERVICE_SINGLE_SEQUENCE' in f['reason'] for f in group.values()),'EXPECTED_LIMIT')
            continue
        for rank,f in group.items():
            i=int(rank)
            expected=(dict(layout='replicated',heads=[0,32]) if v41 else
                      dict(layout='q_gate_k_v',q=[i*8,(i+1)*8],kv=[i,i+1],columns=[4096,256,256]))
            require(f.get('site')==site and f.get('reason')=='ValueError SERVICE_READ_ONLY'
                    and f.get('ownership')==expected and f.get('method')==('SqueezeV1' if v41 else 'SqueezeV2')
                    and hex_id(f.get('witness')),'UNREVIEWED_SITE:'+name+':'+str(f.get('reason'))[:140])
        if v41:
            require(group['0']['replica']==group['1']['replica'] and group['0']['replica'],'REPLICA_DRIFT')
        if not load or name in LOAD_TARGETS:
            targets[name]={k:f['witness'] for k,f in group.items()}
    return dict(boots=boots,targets=targets,scope='isolated-development',expires=int(time.time())+3500)


def stage(doc):
    require(os.environ.get('DCAT_SERVICE_TRIAL_FILE')==str(PERMIT)
            and not PERMIT.is_symlink() and not PERMIT.exists(),'ISOLATED_FILE')
    raw=json.dumps(doc,sort_keys=True).encode()
    with os.fdopen(os.open(PERMIT,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400),'wb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return digest(raw)


def revoke(expected):
    require(PERMIT.is_file() and not PERMIT.is_symlink() and
            digest(PERMIT.read_bytes())==expected,'CHANGED_TRIAL_FILE')
    PERMIT.unlink()


def authorize(trial,session,check_session,software_sha):
    read=lambda p:json.loads(Path(p).read_bytes())
    build=read('/trial/build.json')
    require(digest((Path('/trial')/build['wheel']).read_bytes())==WHEEL,'WHEEL')
    discovery=trial.command('read-only','list fault')
    require(check_session(discovery)==session and
            all(x['software']['sha256']==software_sha for x in discovery['identity']),'WORKER_IDENTITY')
    doc=plan(discovery,read('/evidence/begin.json'),build,read('/trial/profile.json'))
    permit=stage(doc)
    listing=trial.command('initial','list fault')
    require(check_session(listing)==session and
            all(listing['sites'][k].get('permit')==permit for k in doc['targets']),'TRIAL_VISIBILITY')
    require(all('permit' not in entry and 'reason' in entry for name,entry in listing['sites'].items()
                if name not in doc['targets']),'UNEXPECTED_TRIAL_VISIBILITY')
    trial.save('scoped-trial',dict(permit=permit,targets=sorted(doc['targets']),id=session,
                                 expires=doc['expires'],qualification_granted=False))
    return listing
