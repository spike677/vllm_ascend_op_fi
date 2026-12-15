"""Read-only report generation. A mismatch with a dedicated profile is not a service error."""
from importlib.resources import files
import hashlib
import json
import re

def catalog(model):
    if model not in ('q4','v41'):raise ValueError('MODEL')
    data=json.loads(files('dcatpfi_field').joinpath('discovery-catalog.json').read_bytes())[model]
    if [e['row'] for e in data['rows']]!=list(range(1,42)):raise ValueError('CATALOG')
    return data

def reference(model,row):
    if model=='q4':
        return dict(model_len=8192,capacity=8 if row==10 else 1,prefill_budget=8192,
            prefix=False,executor='mp',quantization='ascend',runner_v2='1',dtype='torch.bfloat16')
    return dict(model_len=32768,capacity=1,prefill_budget=16384,prefix=False,block_size=128,
                tp=8,pp=1,dp=1,ep=True,runner_v2='0',quantization='ascend',
                lora=False,speculative=False,**{'async':False})

def configuration_differences(model,row,actual):
    result={}
    for k,v in reference(model,row).items():
        if actual.get(k)!=v:
            result[k]=dict(reference=v,actual=actual.get(k),
                disposition='UNKNOWN' if actual.get(k) is None else 'PROFILE_DIFF')
    return result

def assess(model,entry,ranks):
    i=entry['row']
    flags=[]
    if not entry['experimental_entry']:flags.append('NO_RELEASED_ADAPTER')
    if any(not r['rows'][str(i)]['exact_binding'] for r in ranks):
        flags.append('BINDING_NEEDS_REVIEW')
    if model=='q4' and i in (14,26,28,40):
        if any(r['qsa_hotpath'] is True for r in ranks):flags.append('R1_QSA_FAST_PATH_UNSUPPORTED')
        elif any(r['qsa_hotpath'] is None for r in ranks):flags.append('QSA_BRANCH_UNKNOWN')
    if model=='q4' and i in (6,18,22,30) and any(r['qsa_hotpath'] for r in ranks):
        flags.append('CHECK_FUSED_NORM_MROPE_CALL')
    if model=='q4' and i in (2,9,10,11,20,21,31,37):
        for r in ranks:
            site=r['rows'][str(i)]['exact_binding']
            if not site:continue
            parent=site.rsplit('.',1)[0]
            if r['objects'].get(parent,{}).get('attrs',{}).get('fuse_indexer_projection'):
                flags.append('INDEXER_COLUMNS_NEED_VERIFICATION')
            quant=r['objects'][site].get('quant')
            if not quant or quant.split('.')[-1]!='AscendW8A8DynamicLinearMethod':
                flags.append('CHECK_QUANT_SCHEME')
        if i==10:flags.append('REQUIRE_ACTUAL_BATCH_JOIN')
    if i in (14,15,26,28,40,41) and entry['experimental_entry']:
        if any(r['config'].get('kv_transfer') is not False or r['config'].get('prefix') is not False for r in ranks):
            flags.append('CACHE_OWNERSHIP_REQUIRED')
    if i in (2,12,21,38):flags.append('REQUIRE_GROUP_ISOLATION')
    if i==38 and model=='q4' and any(r['config']['existing_preload'] for r in ranks):
        flags.append('PRESERVE_SITE_PRELOAD')
    return sorted(set(flags))

def aggregate(target,image_id,ranks,expected):
    if target not in ('q4-a2','q4-a3','v41-a3'):raise ValueError('DEPLOYMENT')
    if not re.fullmatch('sha256:[a-f0-9]{64}',image_id):raise ValueError('IMAGE_ID')
    model=target.split('-')[0]
    spec=catalog(model)
    ids=[r['rank'] for r in ranks]
    if not expected or len(set(expected))!=len(expected) or sorted(ids)!=sorted(expected):raise ValueError('RANK_SET')
    if len({r['probe_sha256'] for r in ranks})!=1 or not ranks[0]['probe_sha256']:raise ValueError('PROBE_ID')
    by_id={r['rank']:r for r in ranks}
    for r in ranks:
        if r.get('error'):raise ValueError('WORKER_REFUSED')
        for name,group in r['topology'].items():
            if group is None:continue
            if (r['rank'] not in group or len(group)!=len(set(group)) or
                any(peer not in by_id or by_id[peer]['topology'].get(name)!=group for peer in group)):
                raise ValueError('GROUP_MISMATCH')
        if len(r['topology']['tp'])!=r['config']['tp']:raise ValueError('TP_SIZE')
        if r['config']['ep'] and not r['topology'].get('ep'):raise ValueError('EP_GROUP_UNKNOWN')
        if any(r['rows'][str(e['row'])]['version']!=e['version'] for e in spec['rows']):raise ValueError('CATALOG_DRIFT')
    rows=[]
    for entry in spec['rows']:
        i=entry['row']
        rows.append(dict(row=i,version=entry['version'],profile=entry['validation_profile'],
            review=assess(model,entry,ranks),
            binding_ranks=sorted(r['rank'] for r in ranks if r['rows'][str(i)]['exact_binding']),
            differences={r['rank']:configuration_differences(model,i,r['config']) for r in ranks},
            call_observed=None,trial=None,consumer=None,recovery=None,health=None,idle_audit=None,
            qualification_granted=False))
    return dict(schema='dcat.readonly.v1',target=target,declared_image_id=image_id,
       reference_zip_sha256=spec['zip_sha256'],workers=sorted(ranks,key=lambda x:x['rank']),
       eager_prerequisite_met=all(r['config']['eager'] is True for r in ranks),rows=rows,
       injected=False,inference_requested=False,qualification_granted=False)
