"""Parse and verify signed window records without invoking the old image builders."""
import hashlib
import json
from pathlib import Path
import tarfile

D = Path(__file__).resolve().parent
O = D.parents[2]/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214'
ROOT=O/'service20'
OUTPUT=O/'service20'


def check(v, msg):
    if not v:
        raise ValueError(msg)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def pack(data):
    return (json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()


def q4_measured_role(info,pre):
    if __package__ == 'replay':
        from service_trial21 import Q4, ROLE_WHEEL, ALIAS_WHEEL, CACHE_WHEEL, KEY_WHEEL, MLP_WHEEL, MOE_WHEEL, TAIL_WHEEL, GATE_WHEEL, VOCAB_WHEEL, ORDER_WHEEL, OUTPUT_WHEEL, SAMPLING_WHEEL, RANGE_WHEEL, DESTINATION_WHEEL, MASS_WHEEL, ATTENTION_WHEEL, SURVEY_BUILDS
    else:
        from ..service_trial21 import Q4, ROLE_WHEEL, ALIAS_WHEEL, CACHE_WHEEL, KEY_WHEEL, MLP_WHEEL, MOE_WHEEL, TAIL_WHEEL, GATE_WHEEL, VOCAB_WHEEL, ORDER_WHEEL, OUTPUT_WHEEL, SAMPLING_WHEEL, RANGE_WHEEL, DESTINATION_WHEEL, MASS_WHEEL, ATTENTION_WHEEL, SURVEY_BUILDS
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
        if __package__ == 'replay':
            from service_trial21 import INDEX_WHEEL, protocol as index_plan
        else:
            from ..service_trial21 import INDEX_WHEEL, protocol as index_plan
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


def attention_completion(data,info):
    """The archive contains the frozen input manifest, not a second copy of the driver."""
    if 'device/completed.json' not in data:
        return False
    if __package__ == 'replay':
        from service_trial21 import ATTENTION_BUILDS
    else:
        from ..service_trial21 import ATTENTION_BUILDS
    marker=json.loads(data['device/completed.json']).get('attention_survey') is True
    included='attention_survey.py' in json.loads(data['in/inputs.json'])
    selected=info['build']['sha256'] in ATTENTION_BUILDS
    if not (selected or marker or included):
        return False
    check(selected and included and marker and info['native_preflight']['measure'],
          'ATTENTION_ARTIFACT')
    return True
