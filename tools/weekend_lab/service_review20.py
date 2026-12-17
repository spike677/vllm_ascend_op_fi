"""Independent streaming verification of the installed API windows, including large logits."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from zipfile import ZipFile

from q4_preflight19 import check, sha, O
from q4_compare19 import pack

OUTPUT=O/'service20'


def q4_measured_role(info,pre):
    from service_trial21 import Q4,ROLE_WHEEL,ALIAS_WHEEL,CACHE_WHEEL,KEY_WHEEL,MLP_WHEEL, MOE_WHEEL, TAIL_WHEEL, GATE_WHEEL, VOCAB_WHEEL, ORDER_WHEEL, OUTPUT_WHEEL, SAMPLING_WHEEL, RANGE_WHEEL, DESTINATION_WHEEL, MASS_WHEEL, ATTENTION_WHEEL, SURVEY_BUILDS
    return (info['check']['image']==Q4[0] and info['build']['sha256'] in (ROLE_WHEEL,ALIAS_WHEEL,CACHE_WHEEL,KEY_WHEEL,MLP_WHEEL,MOE_WHEEL,TAIL_WHEEL,GATE_WHEEL,VOCAB_WHEEL,ORDER_WHEEL,OUTPUT_WHEEL,SAMPLING_WHEEL,RANGE_WHEEL,DESTINATION_WHEEL,MASS_WHEEL,ATTENTION_WHEEL,*SURVEY_BUILDS) and
            pre['parsed']['role']=='qkv' and '--enable-prefix-caching' in pre['launch'] and
            '--async-scheduling' in pre['launch'])


def read_archive(folder, *, keep_sampling=False):
    data, hashes = {}, {}
    p=folder/'evidence.tar.gz'
    with tarfile.open(p,'r|gz') as archive:
        for member in archive:
            if member.isdir():continue
            name=member.name
            check(member.isfile() and name not in hashes, 'DUPLICATE_OR_SPECIAL')
            raw=archive.extractfile(member).read()
            hashes[name]=sha(raw)
            if name.endswith(('.json','.log','.jsonl','.txt','.cfe')) or (
                    name.startswith(('device/survey-', 'device/image-wave-')) and name.endswith('.raw')) or (
                    name.startswith('device/attempt-') and name.endswith('.raw') and (
                        '/index-' in name or (keep_sampling and name.endswith(('/work-0.raw','/work-1.raw'))))):
                data[name]=raw
    def read(name):
        return json.loads(data[name+'.json'])
    info=dict(archive=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),files=len(hashes),
              inputs=hashes['in/inputs.json'],build=read('in/build'),qualification_granted=False)
    manifest=read('in/inputs')
    protocol='index-protocol.json'
    if protocol in manifest or 'in/'+protocol in data or any(k.startswith('device/index-rank-') for k in hashes):
        from service_trial21 import INDEX_WHEEL
        from index_run52 import protocol as index_plan
        # The compact tar contains the input manifest. Bind its original companion
        # file without adding synthetic members to the tar or its file digest map.
        source='in/'+protocol
        included=source in data
        if not included:
            data[source]=(folder/source).read_bytes()
        check(info['build']['sha256']==INDEX_WHEEL and
              sha(data[source])==manifest.get(protocol) and
              json.loads(data[source]) in (index_plan(False),index_plan(True)),
              'INDEX_PROTOCOL_IDENTITY')
        info['index_protocol']=dict(sha256=manifest[protocol],in_archive=included)
    for stage in ('check','device'):
        if stage+'/state.json' not in data:continue
        state=read(stage+'/state')
        expected=read(stage+'/files')
        contents={k[len(stage)+1:]:v for k,v in hashes.items()
                  if k.startswith(stage+'/') and k!=stage+'/files.json'}
        check(expected==contents and state['inputs']==info['inputs'],'EVIDENCE_DRIFT')
        error = state.get('error')
        if isinstance(error,str) and error.startswith('TARGET_DEVICE_ASSIGNED:'):
            # Preserve the original alert in the archive. Omit third-party identifiers.
            error = 'TARGET_DEVICE_ASSIGNED'
        info[stage]=dict(image=state['image'],result=state['phase'],error=error,
                         files=len(expected),sha256=hashes[stage+'/files.json'],
                         seconds=round(state['finished']-state['started'],2))
        if stage=='device':
            info['model']=state.get('model')
            info['window']={k:state.get(k) for k in ('started','finished','free','free_after')}
            guard=[json.loads(line) for line in data['bounded.jsonl'].splitlines()]
            check(guard[-1]['phase']=='guard_ended','GUARD')
            log=data.get('device/trial.log',b'')
            info.update(guard_ended=True,stops=sum(e['phase']=='stopped' for e in guard),
                        cleanup_warning=b'resource_tracker:' in log)
        if stage=='check' and state['phase']=='FINISHED':
            pre=read('check/precheck')
            if pre.get('discovery'):
                check(pre['plugin'] is pre['trial'] is pre['control'] is False and
                      pre['devices_used'] is False and pre['argv'][:2]==['vllm','serve'] and
                      'dcatpfi_service' not in pre['framework_plugins'] and
                      'discovery_entry.sh' in manifest and 'service_trial20.sh' not in manifest,
                      'DISCOVERY_PREFLIGHT')
                info['discovery_preflight']={k:pre[k] for k in ('argv','plugin','framework_plugins')}
            if pre.get('plain'):
                check(not pre['plugin'] and not pre['devices_used'] and pre['argv'][:2]==['vllm','serve']
                      and all(p not in pre['argv'] for p in pre['delta']),'PLAIN_PREFLIGHT')
                info['plain_preflight']=pre
                continue
            if 'launch' in pre:
                check(pre['launch']==['vllm','serve',*pre['args']] and pre['local_only'] and
                      (not pre['measure'] or ('--skip-tokenizer-init' in pre['launch'] or
                       q4_measured_role(info,pre)) and pre['launch'][pre['launch'].index('--max-num-seqs')+1]=='8') and
                      not pre['devices_used'] and pre['plugin'],'NATIVE_PREFLIGHT')
                info['native_preflight']={k:pre[k] for k in ('launch','middleware','local_only','measure','plugin')}
                if 'acl' in pre:
                    check(pre['acl'].startswith('/usr/local/Ascend/'),'CANN_PATH')
                    info['native_preflight']['acl']=pre['acl']
            installed=pre['software']
            info['installed']=dict(version=installed['version'],sha256=installed['sha256'])
    return data, hashes, info


def concurrent(read, data, hashes):
    summary=read('completed')
    check(summary['loaded']==[1,1] and all(summary['tokens']), 'LOAD_OR_TOKENS')
    for name in ('base','cold','warm','different','open-request','close-request'):
        check(read(name)['ended']>read(name)['started'], 'CLOCK')
    windows={}
    for count in (1,2,8):
        group=[read(f'parallel-{count}-{i}') for i in range(count)]
        start=max(x['started'] for x in group)
        stop=min(x['ended'] for x in group)
        check(start<stop,'NO_OVERLAP')
        windows[count]=dict(first_start=min(x['started'] for x in group),
                            last_finish=max(x['ended'] for x in group),overlap=stop-start)
    check(read('eight')['ended']<=windows[1]['first_start'] and
          windows[1]['last_finish']<=windows[2]['first_start'] and
          windows[2]['last_finish']<=windows[8]['first_start'] and
          windows[8]['last_finish']<=read('close-request')['started'],'WAVE_ORDER')
    first,last=read('first'),read('second')
    check(first['active_key']==last['active_key'] and first['service']==last['service'],'OWNER_DRIFT')
    evidence=[]
    for i,r in enumerate(last['ranks']):
        rank=r['rank']
        check(first['ranks'][i]['rank']==rank,'RANK_DRIFT')
        a,b=[x['ranks'][i]['value']['report'] for x in (first,last)]
        def delta(k):
            return {key:v-a[k].get(key,0) for key,v in b[k].items()}
        d=delta('batches')
        c=delta('attempts')
        check(not b['first_failure'] and c['consumed']==c['attempts']==sum(d.values())
              and all(n>=0 for n in d.values()) and not c['failed'] and c['hits']>0
              and d.get('8-single',0)+d.get('8-multi',0)>0,'JOIN')
        path='device/logits-rank-'+str(rank)+'/'
        trace=[json.loads(line) for line in data[path+'index.jsonl'].splitlines()]
        stat=read('end')['ranks'][i]['value']['trace']
        check(len(trace)==stat['calls'] and not stat['failed'] and not stat['dropped'],'LOGITS')
        for j,t in enumerate(trace,1):
            check(j==t['step'] and hashes[path+('%05d.bin'%j)]==t['sha256'],'LOGITS_HASH')
        evidence.append(dict(rank=rank,delta=d,counts=c,trace=stat,
                             membership=[x['membership_sha256'] for x in [a,b]]))
    check(len(evidence)==2 and evidence[0]['membership']==evidence[1]['membership'],'MEMBERS')
    for label in ('open','close','again0-open','again0-close','again1-open','again1-close'):
        stage=read(label)
        check(not stage['exit_code'] and stage['evidence']['applied']['proof']['prefix_reset_verified'],'PREFIX')
        if label.endswith('close'):
            check(stage['recovery_proven'] and all(r['bytes_verified'] and r['idle_audit']
                  for r in stage['ranks']),'RESTORE')
    check(read('repeat')['exit_code']==4,'REPEAT')
    check(all(r['value']['report']['idle'] for r in read('end')['ranks']),'IDLE')
    return dict(results=summary,parallel_intervals=windows,ranks=evidence,
                repeat_restored=[read('again'+str(i)+'-restored')['tokens']==read('base')['tokens']
                                 for i in (0,1)], independent_b8_increment=True, per_request_join_proven=False)


def attention_completion(data,info):
    """The archive contains the frozen input manifest, not a second copy of the driver."""
    if 'device/completed.json' not in data:
        return False
    from service_trial21 import ATTENTION_BUILDS
    marker=json.loads(data['device/completed.json']).get('attention_survey') is True
    included='attention_survey.py' in json.loads(data['in/inputs.json'])
    selected=info['build']['sha256'] in ATTENTION_BUILDS
    if not (selected or marker or included):
        return False
    check(selected and included and marker and info['native_preflight']['measure'],
          'ATTENTION_ARTIFACT')
    return True


def review(rev):
    folder=Path('.codex-tmp/dcat-blue-1215-service-'+rev)
    data, hashes, info=read_archive(folder)
    def read(name):return json.loads(data['device/'+name+'.json'])
    if rev=='r4':
        info['concurrency']=concurrent(read,data,hashes)
    if 'device/initial.json' in data or 'device/catalogue.json' in data:
        from service_audit20 import validate_archive
        validate_archive(data,read,hashes,info)
        if 'device/listener.json' in data:
            wheel=folder/'in'/info['build']['wheel']
            check(sha(wheel.read_bytes())==info['build']['sha256'],'LOCAL_WHEEL')
            with ZipFile(wheel) as z:
                installed={p:sha(z.read(p)) for p in z.namelist() if p.endswith('.py')}
            info['workers']=[]
            for worker in read('initial')['identity']:
                w=worker['software']
                check(w['version']==info['installed']['version'] and 'site-packages' in w['root'] and
                      all(installed.get(p)==h for p,h in w['loaded'].items()) and
                      all(p in w['loaded'] for p in ('dcatpfi_tools/service_native.py',
                          'fault_injection/b3/service_worker.py','fault_injection/b3/service_catalogue.py')),
                      'INSTALLED_WORKER')
                info['workers'].append(dict(rank=worker['rank'],boot_sha256=sha(str(worker['boot']).encode()),
                                            location='site-packages',loaded=w['loaded']))
    if 'device/trial.log' in data and info['device']['result']!='FINISHED':
        lines=data['device/trial.log'].decode('utf8','replace').splitlines()
        info['failure']=next((x for x in lines if x.startswith(('ValueError:', 'RuntimeError:',
                 'KeyError:', 'TypeError:', 'AssertionError:'))),lines[-1])[:145]
        if 'device/last-state.json' in data:
            marker=read('last-state')
            info['interrupted']={k:marker.get(k) for k in ('folder','public','stage','reason')}
    if 'device/release.json' in data:
        info['release']=read('release')
    if 'device/after.txt' in data:
        after=data['device/after.txt'].decode('utf8','replace')
        info['no_process_after']=[n for n in (2,5) if 'No running processes found in NPU '+str(n)+' ' in after]
    if 'device/listener.json' in data:
        plain='plain_preflight' in info
        info['listener']=read('listener')
        check(info['listener']['business_status']==404, 'ADMIN_LISTENER')
        if 'device/chat.json' in data:
            chat=read('chat')
            info['chat']=(dict(applicable=True,completion_tokens=chat['usage']['completion_tokens'])
                          if chat.get('choices') else dict(applicable=False,reason=chat['reason']))
        if 'device/warm-up.json' in data:
            warm=read('warm-up')
            info['warmup']=dict(duration=warm['duration'],choices=len(warm['tokens']),sha256=hashes['device/warm-up.json'])
        if 'device/completed.json' in data:
            if plain:
                check(read('completed')['argv']==info['plain_preflight']['argv'] and
                      read('completed')['plain'] and 'device/identity.json' not in data,'PLAIN_COMMAND')
            else:
                check(read('identity')['entry']==info['native_preflight']['launch'],'LAUNCH_DRIFT')
            if info['device']['result']=='FINISHED' or 'release' in info:
                check(info.get('release',{}).get('removed') and info['guard_ended'],'RELEASE')
            else:
                info['release_unproven']=True
        if 'device/stream.json' in data and 'device/cancel.json' in data:
            stream,cancel=read('stream'),read('cancel')
            check(stream['frames'][-1]=='DONE' and len(cancel['frames'])==1 and
                  ((plain and stream['inflight'] is None and cancel['inflight'] is None) or
                   (not plain and stream['inflight']==cancel['inflight']==0)),'STREAM_CHECK')
            info['stream']=dict(done=True,frames=len(stream['frames'])-1,disconnect_after=1,inflight=cancel['inflight'])
    if 'device/completed.json' in data and read('completed').get('stress'):
        from service_load_review20 import review_load
        review_load(read,hashes,info)
    if 'discovery_preflight' in info and 'device/completed.json' in data:
        import importlib.util
        source=Path(__file__).resolve().parents[1]/'service_validation'/'visual_evidence.py'
        spec=importlib.util.spec_from_file_location('visual_evidence',source)
        reviewer=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reviewer)
        info['image_discovery']=reviewer.read_only(folder,data,hashes,info)
    if attention_completion(data,info):
        import importlib.util
        source=Path(__file__).resolve().parents[1]/'service_validation'/'attention_evidence.py'
        spec=importlib.util.spec_from_file_location('attention_evidence',source)
        reviewer=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reviewer)
        common=importlib.util.spec_from_file_location('projection_evidence',
                                                       source.with_name('projection_evidence.py'))
        protocol=importlib.util.module_from_spec(common)
        common.loader.exec_module(protocol)
        info['attention']=reviewer.review(folder,data,hashes,info,protocol.unarmed)
    if 'device/completed.json' in data and read('completed').get('survey'):
        from service_trial21 import SURVEY_BUILDS
        check(info['build']['sha256'] in SURVEY_BUILDS and info['native_preflight']['measure'],
              'SURVEY_ARTIFACT')
        import importlib.util
        source=Path(__file__).resolve().parents[1]/'service_validation'/'projection_evidence.py'
        spec=importlib.util.spec_from_file_location('projection_evidence',source)
        reviewer=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reviewer)
        info['survey']=reviewer.review(folder,data,hashes,info)
    if 'in/index-protocol.json' in data and 'device/completed.json' in data:
        from index_archive52 import review_supplement
        info['index_observation']=review_supplement(data,hashes,read,info)
    (OUTPUT/(rev+'-review.json')).write_bytes(pack(info))
    print(rev,info.get('device',info.get('check')),info['archive'],info.get('failure',''))


if __name__=='__main__':
    for arg in sys.argv[1:]:review(arg)
