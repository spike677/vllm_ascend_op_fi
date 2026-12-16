"""Verify installation and revocation from archived command receipts, outside the service."""
import json
from pathlib import Path

from q4_preflight19 import check, read, sha
from service_audit20 import validate_archive
from service_review20 import read_archive, OUTPUT
from source_review21 import group_identity, validate_routes
from service_trial21 import WHEEL, QSA_WHEEL, CONTRACT_WHEEL, INDEX_WHEEL, QSA_TARGET, plan, ROLE_BUILDS, TEXT_OPS


def same_session(facts, reference):
    check(facts['exit_code']==0 and facts['active_key'] is None and facts['inflight']==0
          and facts['identity']==reference['identity'] and facts['service']==reference['service']
          and facts['qualification_granted'] is False, 'TRIAL_SESSION_DRIFT')


def check_scope(discovery, enabled, after, grant, expected):
    for state in (discovery, enabled, after):
        same_session(state,discovery)
    expected=dict(expected,expires=grant['expires'])
    fingerprint=sha(json.dumps(expected,sort_keys=True).encode())
    targets=expected['targets']
    check(grant['targets']==sorted(targets) and grant['permit']==fingerprint
          and not grant['qualification_granted'],'TRIAL_FILE_MISMATCH')
    check(after['sites']==discovery['sites'] and set(enabled['sites'])==set(after['sites']),
          'TRIAL_NOT_REVOKED')
    for name, prior in discovery['sites'].items():
        view=enabled['sites'][name]
        check('reason' in prior and 'permit' not in prior,'TRIAL_INITIAL')
        if name not in targets:
            if view!=prior:
                check('reason' in view and 'permit' not in view and
                      set(view['discovery'])==set(prior['discovery']) and all(
                          v == dict(prior['discovery'][i], reason='ValueError SERVICE_TRIAL_TARGET')
                          for i,v in view['discovery'].items()),'TRIAL_EXCLUSION')
            continue
        check(view.get('permit')==fingerprint and 'reason' not in view
              and set(view['discovery'])==set(targets[name]),'TRIAL_SCOPE')
        for i, fact in view['discovery'].items():
            original=dict(prior['discovery'][i])
            check(original.pop('reason')=='ValueError SERVICE_READ_ONLY' and
                  fact==dict(original,permit=fingerprint) and view['site']==fact['site'] and
                  fact['witness']==targets[name][i],'TRIAL_TARGET_CHANGED')
    return fingerprint


def recovered_row(row, reader, shared=False):
    if shared:
        final=row['final']
        stats=final['attempts']
        # step() captures final before detach. The authenticated close reply
        # also contains a fresh post-detach report and a per-rank idle audit.
        after=row.get('report') or {}
        return (not reader and final['mode']=='shared_int8' and not final.get('physical_recovery')
                and final['persistent_writes']==0 and not final['missing']
                and type(final.get('pins')) is int and final['pins']>0 and final.get('idle') is False
                and after.get('idle') is True and type(after.get('pins')) is int and after['pins']==0
                and row.get('stage')=='applied' and row.get('action')=='disable'
                and all(row.get(k) is True for k in ('ok','synchronized','local_cache_isolated'))
                and all(type(row.get(k)) is int and row[k]==0 for k in
                        ('active_readers','pending_outputs','pending_streams','hooks','leases','owners','bindings'))
                and not final['rejected'] and not final['first_failure'] and not stats['failed']
                and stats['attempts']==stats['consumed']==stats['hits']+stats['skips']
                and stats['hits']>0)
    if reader:
        final=row['final']
        return (not final.get('physical_recovery') and final['mode']=='previous'
                and not final['recovery_required'] and final['readers_verified']['restored_rows']>0)
    return bool(row['final']['physical_recovery']) and all(
        s['bytes']>0 and s['before_sha256']==s['restored_sha256'] for s in row['final']['physical_recovery'])


def revoked_binding(permit, opened, marker, closed, idle, ranks, *, reader=False, shared=False):
    from service_trial21 import SHARED
    key=opened['active_key']
    stamp=closed['evidence']['stamp']
    check(key['name']==(SHARED if shared else QSA_TARGET if reader else 'b3.row2.weight_requant') and opened['evidence']['permit']==permit
          and marker=={'permit':permit,'owner':key['owner'],'generation':key['key'][2]} and
          stamp==dict(service=key['key'][0],owner=key['owner'],generation=marker['generation'],action='disable'),
          'REVOKE_OWNER')
    check(closed['recovery_proven'] and idle['active_key'] is None and idle['inflight']==0
          and sorted(r['rank'] for r in closed['ranks'])==sorted(ranks)
          and all(r['owner']==key['owner'] and r['generation']==marker['generation']
                  and r['restored'] and r['bytes_verified'] and r['idle_audit']
                  and recovered_row(r,reader,shared)
                  for r in closed['ranks']),'REVOKE_RECOVERY')


def runtime_group(identity, run, members, entry):
    """The earlier projection summary omitted the lengths of the effective V1/V2 deployment."""
    from q4_compare19 import pack
    check(entry==run['native_preflight']['launch'] and entry[:2]==['vllm','serve'],'ROLE_COMMAND')
    check([r['rank'] for r in members]==identity['ranks'] and members and
          all(r['runtime']==members[0]['runtime'] for r in members),'ROLE_RUNTIME_GROUP')
    runtime=members[0]['runtime']
    for arg,field in (('--max-model-len','max_model_len'),('--max-num-batched-tokens','max_batched_tokens'),
                      ('--max-num-seqs','capacity'),('--tensor-parallel-size','tp_size')):
        check(entry.count(arg)==1 and entry[entry.index(arg)+1]==str(runtime[field]),'ROLE_CLI_RUNTIME')
    deployment=dict(identity['deployment'],runtime=runtime,launch=entry)
    return dict(identity,base_deployment_sha256=identity['deployment_sha256'],
                deployment=deployment,deployment_sha256=sha(pack(deployment)))


def replay(rev, model, *, reader=False, artifact=None):
    artifact=artifact or (QSA_WHEEL if reader else WHEEL)
    text=artifact in ROLE_BUILDS
    check(artifact in (WHEEL, QSA_WHEEL, CONTRACT_WHEEL, INDEX_WHEEL, *ROLE_BUILDS) and reader==(artifact==QSA_WHEEL),
          'UNREVIEWED_BUILD_SCOPE')
    folder=Path('.codex-tmp/dcat-blue-1215-service-'+rev)
    doc=read(OUTPUT/(rev+'-review.json'))
    data, hashes, info=read_archive(folder)
    check(doc['archive']==info['archive'] and doc['inputs']==info['inputs'] and
          info['build']['sha256']==artifact and info['guard_ended'] and
          info['device']['result']=='FINISHED','TRIAL_ARCHIVE')
    def get(label):
        return json.loads(data['device/'+label+'.json'])
    identity=group_identity(doc)
    load='representatives' in doc
    check(not reader or (model=='q4' and not load),'READER_SCOPE')
    if not load:
        validate_routes(doc,identity)
    validate_archive(data,get,hashes,info)
    if load:
        from service_load_review20 import review_load
        review_load(get,hashes,info)
    if artifact==INDEX_WHEEL:
        from index_archive52 import review_supplement
        info['release']=get('release')
        check(info['release']==doc['release'] and info['release']['exit']==0,'INDEX_RELEASE')
        check(model=='v41' and not load and not reader and doc['listener']['measure'] and
              info['index_protocol']==doc['index_protocol'] and
              json.loads(json.dumps(review_supplement(data,hashes,get,info)))==doc['index_observation'],'INDEX_REPLAY')
    fields=['closed','profiles','model','installed','device','representatives' if load else 'validated']
    check(all(info[k]==doc[k] for k in fields),
          'TRIAL_REVIEW_DRIFT')
    discovery,enabled,grant=[get(k) for k in ('read-only','initial','scoped-trial')]
    profile=read(folder/'in/profile.json')
    multi=model=='v41' and all(x['capacity']==8 for x in doc['profiles'])
    measure=(multi or text) and doc['listener']['measure']
    operation=('multi-measure' if measure else 'multi') if multi else ('admission-load' if load else 'admission')
    if multi and load:
        check(not measure,'LOAD_MEASUREMENT')
        operation='multi-load'
    if text:
        operation=profile['operation']
        check(operation in TEXT_OPS and operation.endswith('-load')==load and operation.endswith('-measure')==measure,
              'ROLE_OPERATION')
    manifest=json.loads(data['in/inputs.json'])
    check(all(sha((folder/'in'/k).read_bytes())==h for k,h in manifest.items()),'INPUTS')
    parsed=json.loads(data['check/precheck.json'])['parsed']
    check(all(r['runtime']['outer_type']==parsed['outer'] and r['runtime']['text_type']==parsed['text']
              and r['runtime']['model_role']==parsed['role']
              and r['runtime']['architectures']==parsed['architectures'] for r in enabled['identity']),
          'PRECHECK_VS_RUNTIME')
    if not text:
        check(not any('fault_injection/b3/service_position_ops.py' in x['loaded'] for x in doc['workers']),
              'UNREVIEWED_MODULE')
    identity_fields=dict(service=enabled['service'],workers=enabled['identity'],arguments=get('identity')['entry'][2:],
                         build=hashes['in/build.json'],profile=manifest['profile.json'])
    check(sha(json.dumps(identity_fields,sort_keys=True).encode())==grant['id'],'DEPLOYMENT_HASH')
    check(profile['model']==model and profile['operation']==operation
          and get('identity')['id']==grant['id'] and
          get('identity')['sites']==enabled['sites'],'TRIAL_ID')
    expected=plan(discovery,get('begin'),info['build'],profile)
    shared=False
    if artifact==INDEX_WHEEL:
        from index_run52 import constrain,only_shared
        protocol=json.loads(data['in/index-protocol.json'])
        shared=only_shared(protocol)
        expected=constrain(expected,protocol)
    last,=[k.split('/')[1] for k in data if k.endswith('/after-revoke.json')]
    root=last+('/shared_int8-dcat/' if shared else '/previous-cfe/' if reader else '/weight-dcat/' if measure else '/weight-cfe/')
    labels=('read-only','initial',last+'/after-revoke')
    for label in labels:
        check(get(label+'-command')=={'argv':['dcat','list fault'],'exit':0},'TRIAL_LIST')
    fingerprint=check_scope(discovery,enabled,get(labels[-1]),grant,expected)
    if text:
        identity=runtime_group(identity,doc,enabled['identity'],get('identity')['entry'])
    if text and load:
        from role_review24 import validate_stress
        return validate_stress(doc,identity,grant,expected,parsed,profile,data,hashes,get,keys=labels)
    if text:
        from role_review24 import validate_roles
        return validate_roles(doc,identity,grant,expected,parsed,profile,data,hashes,get,keys=labels)
    if not load:
        revoked_binding(fingerprint,*(get(root+k) for k in
                        ('open','revoked-before-clean','close','idle')),identity['ranks'],reader=reader,shared=shared)
        public='quant.batch_scale_crowding' if shared else 'projection.input_buffer_swap' if reader else 'weight.requant_bias'
        argv=['dcat','clean '+public] if measure else ['dcatpfi-registry','disable',public]
        check(get(root+'close-command')=={'argv':argv,'exit':0},
              'TRIAL_CFE_DISABLE')
    for k in data:
        if k.endswith('/open.json') and k.startswith('device/attempt-'):
            item=json.loads(data[k])
            name=item['active_key']['name']
            check(item['evidence']['permit']==fingerprint and name in expected['targets']
                  and item['evidence']['discovery']==enabled['sites'][name]['discovery'],'UNBOUND_ENABLE')
    keys=[*labels,'begin','identity','scoped-trial','completed','release']
    if not load:
        keys.extend(root+k for k in
                ('open','revoked-before-clean','close','restored','idle','close-command'))
    facts={name:{rank:r['ownership'] for rank,r in enabled['sites'][name]['discovery'].items()}
           for name in expected['targets']}
    return dict(group=identity,targets=facts,parsed=parsed,precheck_sha256=hashes['check/precheck.json'],
                runtime=[x['runtime'] for x in enabled['identity']], reverted_to_read_only=True,
                revoked_before_persistent_clean=None if load or reader or shared else True,real_elf=False,qualification_granted=False,
                **({'revoked_before_input_clean':True} if reader else {}),
                **({'revoked_before_shared_clean':True} if shared else {}),
                sha256={k:hashes['device/'+k+'.json'] for k in keys})
