"""Verify measured evidence. Mechanism classification remains an independent review."""
import re

from service_recovery20 import check


def sha(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def role_metrics(recipe,records):
    mode=recipe['mode']
    norm=mode in ('norm_output','variance_over','variance_under')
    check(mode in ('norm_output','variance_over','variance_under','position_clip','previous_position')
          and recipe['role']==('norm' if norm else 'rotary'),'ROLE_RECIPE')
    q4=recipe['consumer'] in ('rotary_emb.forward','_forward_prepared')
    reader=('rotary_emb.forward' if q4 else 'dsa_v41_forward') if norm else (
        '_forward_prepared' if q4 else 'npu_sparse_flash_mla')
    check(reader==recipe['consumer'],'ROLE_READER')
    result={}
    pairs=set()
    for k,sample in records.items():
        if sample['detail']['code']!='CHANGED':
            continue
        m=sample['detail']['metrics']
        check(sha(sample['source']) and sha(sample['output']) and
              len(sample['per_request_output'])==int(k.split('-')[0]) and
              all(sha(h) for h in sample['per_request_output']) and
              m['reader']==reader and m['changed']>=m['changed_rows']>0,'ROLE_SAMPLE')
        if norm:
            check(sha(m['reference']) and sha(m['operand']) and m['reference']!=m['operand']
                  and 0<m['epsilon']<1 and m['weight_offset']==int(q4),'MOMENT_INPUT')
            if not q4:
                check(sha(m['projected_q']) and sha(m['projected_qr']),'PROJECTION_READER')
        else:
            if q4:
                check(sha(m['operand']) and sample['source']!=m['operand'],'TABLE_SOURCE')
            else:
                check(len(m['reference'])==len(m['operand'])==2 and
                      all(map(sha,m['reference']+m['operand'])) and m['reference']!=m['operand'] and
                      m['geometry'][1:]==[128,1,512] and sha(m['cache_read']),'SWA_PUBLICATION')
            for row in m['mapping']:
                check(len(row)==(2 if q4 else 4) and all(type(x) is int and x>=0 for x in row),'ROW_FORMAT')
                pos,dest=row[:2]
                check(dest==(min(pos,4095) if mode=='position_clip' else max(pos-1,0)),'ROW_MAPPING')
                if not q4:
                    check(0<row[2]<m['geometry'][0] and row[3]==pos%128,'SWA_COORD')
                pairs.add((pos,dest))
        result[k]=m
    if mode=='position_clip' and not {(4095,4095),(4096,4095),(4097,4095)}<=pairs:
        return {}
    if mode=='previous_position' and not any(a>b for a,b in pairs):
        return {}
    return result

def checked_band(report,*,role='rotary'):
    facts=report['swa_band']
    counts=report['attempts']
    check(role in ('rotary','alias','main_cache') and report['role']==role and report['reader']=='npu_sparse_flash_mla'
          and facts['window']==128 and facts['checked']==counts['attempts']==counts['consumed']>0
          and counts['failed']==0 and not report['first_failure'],'SWA_NATIVE_READER')
    n=facts['expired_aliases']
    s=facts['sample']
    check(type(n) is int and n>=0 and (s is None)==(n==0),'SWA_ALIAS_SAMPLE')
    if s is not None:
        check(s['page']>0 and s['end_exclusive']==(s['block']+1)*128
              and 0<s['end_exclusive']<=s['first_read']==max(0,s['first_query']-facts['window']+1)
              and s['writer']!=[s['reader'],s['block']],'SWA_EXPIRED_RANGE')
    return facts


def matches_contract(recipe,meta,model):
    # scope is resolved by the current show/discovery receipt. A static model
    # contract may include its own gain, algorithm, reader and semantic version.
    role=meta['profiles'][model]
    if 'contract' in role:
        contract=role['contract']
        return (contract.get('scope') is None and contract['name']==meta['source']
                and contract['consumer']==role['role_reader']
                and all(recipe[k]==v for k,v in contract.items() if k!='scope'))
    return all(recipe[k]==v for k,v in role.get('semantic',meta['semantic']).items() if k!='consumer')


def role_catalogue(doc):
    from service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_BUILDS, ROLE_WHEEL,SWA_WHEEL,ALIAS_WHEEL,CACHE_WHEEL,JOINT_WHEEL,KEY_WHEEL,MLP_WHEEL, MOE_WHEEL, TAIL_WHEEL, REPLAY_WHEEL, GATE_WHEEL, VOCAB_WHEEL, ORDER_WHEEL, OUTPUT_WHEEL, SAMPLING_WHEEL, RANGE_WHEEL, RANGE_V41_WHEEL, DESTINATION_WHEEL, MASS_WHEEL
    from q4_preflight19 import read
    from service_review20 import OUTPUT
    return read(OUTPUT/{ROLE_WHEEL:'catalogue-dev8.json',SWA_WHEEL:'catalogue-dev9.json',
                        ALIAS_WHEEL:'catalogue-dev11.json',CACHE_WHEEL:'catalogue-dev12.json',
                        JOINT_WHEEL:'catalogue-dev13.json',KEY_WHEEL:'catalogue-dev15.json',
                        MLP_WHEEL:'catalogue-dev18.json',MOE_WHEEL:'catalogue-dev21.json',
                        REPLAY_WHEEL:'catalogue-dev24.json', TAIL_WHEEL:'catalogue-dev23.json',
                        REPLAY_OUTPUT_WHEEL:'catalogue-dev31.json',SAMPLING_WHEEL:'catalogue-dev32.json',RANGE_WHEEL:'catalogue-dev35.json',RANGE_V41_WHEEL:'catalogue-dev36.json',DESTINATION_WHEEL:'catalogue-dev37.json',MASS_WHEEL:'catalogue-dev38.json',OUTPUT_WHEEL:'catalogue-dev29.json',ORDER_WHEEL:'catalogue-dev28.json',VOCAB_WHEEL:'catalogue-dev27.json',GATE_WHEEL:'catalogue-dev25.json'}[doc['build']['sha256']])


def validate_roles(doc,group,grant,expected,parsed,profile,data,hashes,get,*,keys):
    from q4_preflight19 import read
    from service_review20 import OUTPUT
    from service_trial21 import reviewed_scope,CLIP,text_waves
    catalogue=role_catalogue(doc)
    listing=get('initial')
    scope=reviewed_scope(doc['build'],profile)
    check(catalogue['build']==doc['build']['sha256'] and not doc['qualification_granted'],'ROLE_BUILD')
    selected=expected['targets']
    measure=doc['listener']['measure']
    routes={v['source']:k for k,v in catalogue['public'].items() if v['source'] in selected}
    check(routes.keys()==selected.keys() and selected.keys()<=scope,'ROLE_SELECTION')
    expected_routes={(v,p) for v in routes.values() for p in (['dcat'] if measure else ['dcat','cfe'])}
    if 'norm.output_gain' in routes.values() and not measure:
        expected_routes.add(('norm.output_gain','reopen'))
    observed={(step['public'],step['mode']) for step in doc['validated']}
    check(observed==expected_routes and len(observed)==len(doc['validated']),'ROLE_ROUTES')
    revoked=[]
    verified=[]
    for path in sorted(data):
        if not path.startswith('device/attempt-') or not path.endswith('/open.json'):
            continue
        prefix=path[7:-len('open.json')]
        opened=get(prefix+'open')
        key=opened['active_key']
        name=key['name']
        check(name in routes and opened['evidence']['permit']==grant['permit']
              and opened['evidence']['discovery']==listing['sites'][name]['discovery'],'ROLE_OPEN')
        meta=catalogue['public'][routes[name]]
        item=get(prefix+'result')
        first=get(prefix+'query-0')
        check(item['public']==routes[name] and get('checkpoint-'+prefix.rstrip('/').split('/')[-1])['deployment']==grant['id'] and
              first['active_key']==key,'ROLE_BINDING')
        for rank in first['ranks']:
            recipe=rank['value']['recipe']
            role=meta['profiles'][profile['model']]
            check(recipe['scope']==key['site']==listing['sites'][name]['site'] and
                  role['role_reader']==recipe['consumer'] and matches_contract(recipe,meta,profile['model']),'ROLE_CONTRACT')
        if name==CLIP:
            check([get(prefix+'work-'+str(i))['prompts'] for i in range(4)]==text_waves(),
                  'ROLE_TRIGGER')
        marker='device/'+prefix+'revoked-before-clean.json'
        if marker in data:
            check(get(prefix+'revoked-before-clean')==dict(permit=grant['permit'],owner=key['owner'],
                  generation=key['key'][2]) and item['mode']==('dcat' if measure else 'cfe')
                  and get(prefix+'close')['recovery_proven'],'ROLE_REVOCATION')
            revoked.append(dict(variant=item['public'],sha256=hashes[marker]))
        verified.append((item['public'],item['mode']))
    check(len(revoked)==1 and len(verified)==len(expected_routes) and set(verified)==expected_routes,
          'ROLE_REVOKE_COUNT')
    return dict(group=group,artifact=catalogue['build'],profile=profile,parsed=parsed,
                unavailable={n:get('read-only')['sites'][n]['reason'] for n in scope-selected.keys()},
                targets=sorted(selected),revoked_before_clean=revoked[0],reverted_to_read_only=True,
                measures_enabled=measure,route_count=len(verified),
                verified_routes=sum(bool(v['passed']) for v in doc['validated']),
                sha256={k:hashes['device/'+k+'.json'] for k in (*keys,'scoped-trial','identity','release')},
                real_elf=False,qualification_granted=False)

def validate_stress(doc,group,grant,expected,parsed,profile,data,hashes,get,*,keys):
    from q4_preflight19 import read
    from service_review20 import OUTPUT
    from service_trial21 import load_targets,ROLE_BUILDS
    ROLE_STRESS=load_targets(doc['build']['sha256'],profile['model'])
    catalogue=role_catalogue(doc)
    check(profile['operation'] in ('roles-load','roles-long-load') and not doc['listener']['measure'] and
          catalogue['build']==doc['build']['sha256'] in ROLE_BUILDS and
          set(expected['targets'])==set(ROLE_STRESS),'STRESS_SCOPE')
    by_source={v['source']:k for k,v in catalogue['public'].items()}
    names=[by_source[t] for t in ROLE_STRESS]
    check([r['public'] for r in doc['representatives']]==names,'STRESS_NAMES')
    for i,pub in enumerate(names):
        prefix,={p.rsplit('/',1)[0]+'/' for p in get('load-'+str(i))['files']}
        if profile['operation']=='roles-long-load':
            check(profile['model']=='v41' and
                  all([len(s) for s in get(prefix+phase+'-0')['prompts']]==[4098]
                      for phase in ('base','active','restored')) and
                  [len(s) for s in get(prefix+'mixed')['prompts']]==[4098,62],
                  'LONG_STRESS_INPUT')
        grant_open=get(prefix+'open')
        source=ROLE_STRESS[i]
        check(grant_open['evidence']['permit']==grant['permit'] and
              grant_open['active_key']['name']==source and
              grant_open['evidence']['discovery']==get('initial')['sites'][source]['discovery'],'STRESS_BINDING')
        item=catalogue['public'][pub]
        for member in get(prefix+'last')['ranks']:
            recipe=member['value']['recipe']
            check(recipe['scope']==grant_open['active_key']['site'] and
                  recipe['consumer']==item['profiles'][profile['model']]['role_reader'] and
                  matches_contract(recipe,item,profile['model']),'STRESS_ROLE')
    return dict(group=group,artifact=doc['build']['sha256'],profile=profile,parsed=parsed,
                unavailable={},targets=sorted(expected['targets']),reverted_to_read_only=True,
                route_count=len(names),measures_enabled=False,real_elf=False,qualification_granted=False,
                verified_routes=sum(1 for r in doc['representatives'] if r['passed']),
                sha256={k:hashes['device/'+k+'.json'] for k in (*keys,'scoped-trial','identity','release')})
