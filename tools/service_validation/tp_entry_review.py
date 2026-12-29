"""Offline check of step-aligned dedicated row 38 entry receipts."""
import hashlib
import re
import struct


def check(ok, code):
    if not ok:
        raise ValueError('TP_ENTRY_'+code)


def digest(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def checked_operands(rows, q4, step, participants):
    """Same input and consumer checks for each actual TP participant."""
    import torch
    check(type(step) is int and step > 0 and participants in (2,8) and len(rows)==participants
          and all(type(x['step']) is int and x['step']==step for x in rows),'STEP')
    a=rows[0]
    check(digest(a['request']) and all(x['request']==a['request'] and
          type(x['members']) is type(x['rows']) is int and
          0<a['members']==x['members']<=x['rows']==a['rows'] for x in rows),'SCHEDULE')
    width = 2048 if q4 else 5120
    operands=[]
    returns=[]
    for x in rows:
        src,recv=x['send'],x['received']
        for value in (src,recv):
            check(value['shape']==[x['rows'],width] and value['dtype']=='torch.bfloat16'
                  and len(value['words'])==64 and type(value['ptr']) is int and value['ptr']>0
                  and type(value['stream']) is int and digest(value['sha256'])
                  and all(type(n) is int and -32768<=n<=32767 for n in value['words']),'OPERAND')
        check(src['device']==recv['device'] and src['stream']==recv['stream']
              and src['ptr']==recv['ptr']==x['linear'] and x['reader']==x['published']
              and (x['reader']==recv['ptr']) is q4,'READER')
        check(x['source_unchanged'] is True and digest(x['source'])
              and type(x['changed']) is int and 0<=x['changed']<=x['rows']*width
              and (x['source']!=src['sha256'])==(x['changed']>0),'CHANGE')
        scale,=struct.unpack('>f',bytes.fromhex(x['scale_bits']))
        check(0<=scale<float('inf') and (scale>0 or x['changed']==0),'SCALE')
        send=torch.tensor(src['words'],dtype=torch.int16).view(torch.bfloat16).float()
        check(bool(torch.isfinite(send).all()),'FINITE')
        # Each retained word must be in the BF16 image of this local codebook.
        levels=(torch.arange(-128,128,dtype=torch.float32)*scale).bfloat16().float()
        check(bool(torch.isin(send,levels).all()),'CODEBOOK')
        operands.append(send)
        returns.append(torch.tensor(recv['words'],dtype=torch.int16).view(torch.bfloat16))
    check(all(bool(torch.isfinite(v).all()) and torch.equal(v.view(torch.int16),returns[0].view(torch.int16))
              and x['received']['sha256']==a['received']['sha256']
              for x,v in zip(rows,returns,strict=True)),'SUM')
    return operands,returns


def replay(rows, q4, step):
    import torch
    operands,returns=checked_operands(rows,q4,step,2)
    a,b=rows
    expected=(operands[0]+operands[1]).bfloat16()
    check(bool(torch.isfinite(expected).all()) and all(torch.equal(v,expected) for v in returns)
          and a['received']['sha256']==b['received']['sha256'],'SUM')
    return dict(step=step,rows=a['rows'],batch=a['members'],sampled=64,
                different=int((operands[0]!=operands[1]).sum()),
                same_source=a['source']==b['source'],same_scale=a['scale_bits']==b['scale_bits'],
                changed=[x['changed'] for x in rows],scale=[x['scale_bits'] for x in rows],
                received=a['received']['sha256'])


def review_steps(apis, opened, clean, doc, label, samples, *, continuity=False):
    from fault_injection.b3.service_tp_site import validate_group
    from fault_injection.b3.service_catalogue import CONTRACTS, TP_NAME
    q4=apis[0]['identity'][0]['profile']=='q4-tp2'
    records=opened['evidence']['discovery']
    sites=[records[str(i)] for i in range(2)]
    validate_group(sites,[0,1],CONTRACTS[TP_NAME])
    plan=sites[0]['dispatch']
    check((plan['model']=='q4') is q4,'MODEL')
    previous=[[],[]]
    progress=[]
    prior=None
    for wave in range(len(samples)):
        reports=[r['value']['report'] for r in doc(label+'-query-'+str(wave))['ranks']]
        if continuity:
            from .visual_cases import tp_continuity
            proof=tp_continuity(reports,prior,len(samples[wave]))
            check(proof==doc(label+'-coverage-'+str(wave)), 'TP_COVERAGE')
            progress.append(proof)
            prior=reports
        for i,r in enumerate(reports):
            ev=r['receipts']
            check(r['reader']==plan['consumer'] and r['mode']=='local_int8_sum' and r['gain']==8
                  and r['group_name']==plan['group_name'] and r['rank_index']==i
                  and r['group']==[0,1] and r['monitor_active'] is True and r['native_proven'] is False,
                  'BOUND')
            if continuity:
                previous[i]=ev
                continue
            check(r['sums']==r['readers']==r['unchanged_sources']==r['steps']==len(ev)
                  and r['attempts']['consumed']==len(ev) and r['missing']==r['refusals']==0
                  and r['attempts']['hits']==sum(x['changed']>0 for x in ev)
                  and r['changed_elements']==sum(x['changed'] for x in ev)
                  and len(ev)>len(previous[i]) and ev[:len(previous[i])]==previous[i], 'CONTINUITY')
            check(hashlib.sha256(''.join(x['request'] for x in ev).encode()).hexdigest()==r['membership_sha256']
                  and hashlib.sha256(''.join(x['received']['sha256'] for x in ev).encode()).hexdigest()
                    ==r['digest'],'TRACE')
            previous[i]=ev
    steps=[replay(list(pair),q4,i) for i,pair in enumerate(zip(*previous,strict=True),1)]
    check(all(x['report']=={'idle':True,'pins':0} and x['hooks']==x['bindings']==0
              for x in clean['evidence']['verify']),'AUDIT')
    if continuity:
        check(q4 and len(steps)==32 and [p[0]['steps'] for p in progress[:2]]==[16,32]
              and all(r['steps']>32 for r in prior)
              and [x['final'] for x in clean['evidence']['applied']]==prior, 'TP_POST_CAP')
        return dict(site=sites[0]['site'],dispatch=plan,steps=steps,step_count=prior[0]['steps'],
                    retained=len(steps),omitted=prior[0]['steps']-len(steps),full_replay=False,
                    sampled_rows=sum(x['rows'] for x in steps),sampled=64*len(steps),
                    different=sum(x['different'] for x in steps),native_proven=False,progress=progress)
    return dict(site=sites[0]['site'], dispatch=plan, steps=steps, step_count=len(steps),
                rows=sum(x['rows'] for x in steps), sampled=64*len(steps),
                different=sum(x['different'] for x in steps), native_proven=False)

def review(folder, mapped, abi, *, tp_profile=False):
    from io import BytesIO
    import json
    from pathlib import Path
    import tarfile
    from zipfile import ZipFile
    from dcatpfi_tools.service_install import ROOTS,WITNESS
    from tools.service_validation.dedicated_review import review as review_service
    from tools.service_validation.collective_observation_review import mapping
    proof=json.loads((folder/'evidence.json').read_bytes())
    archive=folder/'evidence.tar.gz'
    result=review_service(archive, tp_profile=tp_profile)
    check(proof['phase']=='FINISHED' and proof['guard_ended'] and proof['image']==abi['image']
          and result['wheel']==proof['build']['sha256'] and proof['inputs']==result['inputs']
          and result['manifest']==proof['device_manifest'] and result['archive']==proof['local_archive_sha256']
          and result['both_and_persistent']==2 and all('sum' in x for x in result['cycles']),
          'CLOSED_ARCHIVE')
    with tarfile.open(archive) as tg:
        def raw(name):
            return tg.extractfile(name).read()
        def doc(name):
            return json.loads(raw(name+'.json'))
        workers=doc('device/startup')[0]['identity']
        module='dcatpfi_tools/service_dedicated_worker.py'
        wheel=raw('in/'+proof['build']['wheel'])
        check(hashlib.sha256(wheel).hexdigest()==result['wheel'],'WHEEL')
        with ZipFile(BytesIO(wheel)) as z:
            files={k:hashlib.sha256(z.read(k)).hexdigest() for k in z.namelist()
                   if k.endswith('.py') and (k.split('/')[0] in ROOTS or k.startswith(WITNESS))}
        software=hashlib.sha256(repr(sorted(files.items())).encode()).hexdigest()
        check(doc('check/precheck')['software']['sha256']==software,'INSTALLATION')
        for x in workers:
            check(x['software']['sha256']==software and not x['measure'] and not x['plugin']
                  and x['software']['loaded'].get(module)==files[module]
                  and all(files[k]==v for k,v in x['software']['loaded'].items()),'WORKER_INSTALLATION')
        check(all(w['native_proven'] is False for w in (c['sum'] for c in result['cycles'])),'SCOPE')
        libraries=mapping(mapped,abi,workers,result['wheel'])
        check(not any(json.loads(l)['phase'] in ('check_error','health_hold')
                      for l in raw('bounded.jsonl').splitlines()),'HEALTH')
        check(doc('device/state')['devices_used'] and not doc('check/state')['devices_used']
              and doc('device/state')['image']==doc('check/state')['image']==abi['image'],'TARGET')
        modules=[module,'dcatpfi_tools/service_dedicated.py','fault_injection/b3/service_worker.py',
                 'fault_injection/engines/collective_quant_error.py']
        if tp_profile:
            modules.append('dcatpfi_tools/service_tp_measurement.py')
        modules.extend('fault_injection/b3/service_tp_'+n+'.py' for n in ('sum','site','operand','receipt','trace'))
        result.update(image=abi['image'], libraries=libraries, application_sources={k:files[k] for k in modules},
                      software=software, runtime=workers[0]['runtime'], members=workers[0]['tp'],
                      release=doc('device/release'), native_proven=False, network_int8_proven=False,
                      cfe='installed registry', yellow_elf=False, devices_used=True, schema=1)
    result['reviewer']={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (Path(__file__),Path(__file__).with_name('dedicated_review.py'),
                                  Path(__file__).with_name('collective_observation_review.py'))}
    return result
