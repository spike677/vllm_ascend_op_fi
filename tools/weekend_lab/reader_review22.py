"""Reconcile the real QSA producer and both readers with each installed command receipt."""
import json
from pathlib import Path
from zipfile import ZipFile

from q4_compare19 import pack
from q4_preflight19 import check, read, sha
from review_admission21 import replay
from service_accept20 import deployed
from service_audit20 import members
from service_review20 import read_archive, OUTPUT
from service_trial21 import CONTRACT_WHEEL, QSA_TARGET, REVIEWED
from source_review21 import validate_routes

NAME='projection.input_buffer_swap'
FIELDS=('shared','independent','restore_checks','restored_rows','index_after_restore','index_independent')


def increments(report, prior, wave, dispatch):
    check(report['dispatch']==dispatch and report['mode']=='previous' and
          not any(report[k] for k in ('first_failure','recovery_required','rejected','missing')),
          'READER_DISPATCH')
    actual=report['readers_verified']
    delta={k:actual.get(k,0)-prior.get(k,0) for k in FIELDS}
    check(set(actual)<=set(FIELDS) and all(type(n) is int and n>=0 for n in delta.values()),
          'READER_COUNTS')
    check(delta['shared']+delta['independent']==wave['attempts']==wave['consumed']
          and delta['shared']==delta['index_after_restore']
          and delta['independent']==delta['index_independent']
          and (not delta['shared'] or dispatch['shared_eligible']), 'READER_PAIR')
    check(delta['restore_checks']>=delta['restored_rows']>=wave['hits']>0
          and wave['matched'] and not wave['failed'], 'READER_RESTORE')
    return delta


def audit(rev):
    root=Path('.codex-tmp/dcat-blue-1215-service-'+rev)
    doc=read(OUTPUT/(rev+'-review.json'))
    deployed(doc,CONTRACT_WHEEL)
    scope=replay(rev,'q4',artifact=CONTRACT_WHEEL)
    seen=validate_routes(doc,scope['group'])
    check(set(scope['targets'])==REVIEWED and scope['revoked_before_persistent_clean']
          and {(NAME,'dcat'),(NAME,'cfe')}<=seen and not doc['closed'], 'READER_SCOPE')
    data,hashes,info=read_archive(root)
    check(info['archive']==doc['archive'] and info['build']==read(OUTPUT/'build-dev7.json'),'READER_ARCHIVE')
    def get(name):
        return json.loads(data['device/'+name+'.json'])
    group=set(scope['group']['ranks'])
    active=get('initial')['sites']
    check(set(active)==REVIEWED,'CATALOGUE')
    selected=active[QSA_TARGET]['discovery']
    launch=root/'in'/info['build']['wheel']
    check(sha(launch.read_bytes())==CONTRACT_WHEEL,'WHEEL')
    with ZipFile(launch) as wh:
        files={k:sha(wh.read(k)) for k in wh.namelist() if k.endswith('.py')}
    reader_path='fault_injection/b3/service_qsa_input.py'
    loaded=[]
    for w in get('initial')['identity']:
        src=w['software']['loaded']
        check(src.items()<=files.items() and w['software']['sha256']==info['installed']['sha256'],
              'READER_ARTIFACT')
        check(reader_path in src, 'READER_NOT_LOADED')
        loaded.append(dict(rank=w['rank'],reader_in_boot_inventory=reader_path in src))
    routes=[]
    for step in doc['validated']:
        if step['public']!=NAME:
            continue
        check(step['row']==20 and step['passed'] and step['public']==NAME and step['primitive']=='previous'
              and step['consumer']=='npu_quant_matmul' and not step['real_elf'] and not step['measured_native']
              and step['native_serve'] and step['audit'] and step['recovered'],'READER_CYCLE')
        suffix='/previous-'+step['mode']+'/'
        prefix,=[k[7:-len('result.json')] for k in data if k.startswith('device/attempt-')
                 and k.endswith(suffix+'result.json')]
        closed=members(get(prefix+'close'),group)
        ranks=[]
        for rank in step['ranks']:
            rid=rank['rank']
            dispatch=selected[str(rid)]['dispatch']
            prior={}
            waves=[]
            check([w['requests'] for w in rank['waves']]==[1,1,2,3],'READER_REQUESTS')
            for n,wave in enumerate(rank['waves']):
                q=prefix+'query-'+str(n)
                r=members(get(q),group)[rid]['value']['report']
                delta=increments(r,prior,wave,dispatch)
                waves.append(dict(**wave,readers=delta,sha256=hashes['device/'+q+'.json']))
                prior=r['readers_verified']
            end=closed[rid]
            check(end['final']['readers_verified']==prior and end['final']['dispatch']==dispatch
                  and not end['final']['recovery_required'] and end['idle_audit'] and end['restored']
                  and end['bytes_verified'] and not end['report']['pins'],'READER_END')
            ranks.append(dict(rank=rid,dispatch=dispatch,totals=prior,waves=waves))
        routes.append(dict(mode=step['mode'],ranks=ranks,commands=step['command_and_result_sha256'],
                           off_token_difference=step['off_token_difference'],audit=True))
    check(sorted(r['mode'] for r in routes)==['cfe','dcat'], 'READER_ROUTES')
    return dict(window=rev,scope=scope,reader_file_sha256=files[reader_path],workers=loaded,
                routes=routes,site_elf=False,a3_hardware=False,qualification_granted=False)


if __name__=='__main__':
    import sys
    _,rev=sys.argv
    data=audit(rev)
    (OUTPUT/(rev+'-readers.json')).write_bytes(pack(data))
    for case in data['routes']:
        print(case['mode'],[r['totals'] for r in case['ranks']])
