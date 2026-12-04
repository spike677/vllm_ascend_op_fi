"""One service, two owners, baseline/fault/off. Trusted local adapter, no grant.

The adapter owns service authentication and maps public/external/HCCL controls.
It must not manufacture evidence for a control path it cannot observe.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

COUNTERS = ('observed', 'eligible', 'attempted', 'applied', 'changed',
            'consumed', 'restored', 'failed')


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha(value):
    return hashlib.sha256(value).hexdigest()


def require(condition, code):
    if not condition:
        raise ValueError(code)


def api_values(reply):
    """Preserve returned tokens/logprobs exactly; never label top5 as full logits."""
    out = []
    for choice in sorted(reply['choices'], key=lambda c: c['index']):
        lp = choice.get('logprobs') or {}
        if 'content' in lp:  # OpenAI chat shape
            tokens = [r['token'] for r in lp['content']]
            values = [r['logprob'] for r in lp['content']]
            top = [{x['token']: x['logprob'] for x in r['top_logprobs']} for r in lp['content']]
        else:
            tokens, values, top = lp.get('tokens'), lp.get('token_logprobs'), lp.get('top_logprobs')
        require(isinstance(tokens, list) and tokens and len(tokens) == len(values or []) == len(top or []),
                'API_TOKEN_LOGPROBS_REQUIRED')
        require(all(isinstance(t, dict) and len(t) >= 5 for t in top), 'API_TOP5_REQUIRED')
        numbers = values + [v for t in top for v in t.values()]
        require(all(type(v) in (int, float) and math.isfinite(v) for v in numbers), 'API_LOGPROBS_NONFINITE')
        out.append(dict(tokens=tokens, token_logprobs=values, top_logprobs=top,
                        text=choice.get('text', choice.get('message', {}).get('content'))))
    require(out, 'API_CHOICES_REQUIRED')
    return out


def compare(before, after):
    if 'nonfinite_logits' in after:
        from tools.nonfinite_effect import validate
        b=api_values(before);e=after['nonfinite_logits']
        validate(e['ranks'],ranks=e['tp'],steps=len(b)*e['max_tokens'])
        require(len(after.get('choices',[]))==len(b),'API_REQUEST_COUNT_CHANGED')
        return dict(tokens_changed=None,text_changed=any(x['text']!=y.get('text') for x,y in zip(b,sorted(after['choices'],key=lambda c:c['index']))),top5_changed=None,full_logits_changed=True,nonfinite_logits=True,exact=False,baseline_sha256=sha(canonical(b)),after_sha256=sha(canonical(after)))
    b, a = api_values(before), api_values(after)
    require(len(b) == len(a), 'API_REQUEST_COUNT_CHANGED')
    return dict(tokens_changed=any(x['tokens'] != y['tokens'] for x, y in zip(b, a)),
                text_changed=any(x['text'] != y['text'] for x, y in zip(b, a)),
                top5_changed=any(canonical(x['top_logprobs']) != canonical(y['top_logprobs']) for x, y in zip(b, a)),
                exact=canonical(b) == canonical(a), baseline_sha256=sha(canonical(b)), after_sha256=sha(canonical(a)))


def run(adapter, prompts, *, temperature=0, max_tokens=4, checkpoint=lambda raw: None):
    """Factory returns a trusted deployment adapter (see product_effect_test.md).

    Each new_session creates a new owner on the SAME service/Worker group.
    No per-user request registration, process creation or permission installation.
    """
    require(prompts and 0 <= temperature and max_tokens > 0, 'INVALID_INPUT')
    sampling = dict(temperature=temperature, seed=42, logprobs=5, max_tokens=max_tokens)
    raw = dict(schema='dcat.effect.raw.v1', identity=adapter.identity(), prompts=prompts,
               sampling=sampling, scopes=[], control_sequence=[], qualification_granted=False)
    raw['tool_sha256'] = sha(Path(__file__).read_bytes())
    def infer(phase):
        method=getattr(adapter,'infer_phase',None)
        return method(prompts,sampling,phase) if method else adapter.infer(prompts,sampling)
    consistency=bool(getattr(adapter,'consistency_contract',False))
    from tools.effect_service_session import ACTIVE
    service=ACTIVE
    cross=bool(service is not None and service.cross)
    raw['consistency_required']=consistency
    if service is not None:
        raw.update(service_baseline=service.reference,cross_process_only=cross,
            implementation_sha256=service.record['implementation_sha256'],tool_manifest_sha256=service.record['tool_manifest_sha256'])
    previous_session=None
    for index in range(1 if cross else 3 if consistency else 2):
        session = previous_session if index==2 else adapter.new_session()
        previous_session=session
        session.effect_cycle=index
        scope = dict(index=index, owner=session.owner, worker_identity=session.worker_identity,
                     controls=[], outputs={})
        if index==2:raw['reopen_scope']=scope
        else:raw['scopes'].append(scope)

        def control(name):
            sequence = len(raw['control_sequence']) + 1
            row = dict(sequence=sequence, owner=session.owner, action=name)
            raw['control_sequence'].append(row); scope['controls'].append(sequence)
            try:
                row['result'] = getattr(session, name)()
                if name in ('enable','disable'):
                    from tools.effect_recovery_protocol import protocol
                    scope['recovery_protocol']=protocol(session)
            except Exception as error:
                row['error'] = dict(type=type(error).__name__, reason=str(error))
                raise
            finally:
                checkpoint(raw)
            return row['result']

        if index!=2:control('attach')
        else:scope['reuse_existing_client']=True
        from tools.effect_recovery_protocol import protocol
        scope['recovery_protocol']=protocol(session)
        factory=getattr(adapter,'scalar_collector_factory',None)
        if service is not None:require(consistency and callable(factory),'SERVICE_BASELINE_SCALAR_COLLECTOR_REQUIRED')
        collector=None;enable_attempted=False
        def collected(phase):
            if collector:collector.begin(phase)
            if phase=='fault_tf':
                forced=dict(sampling);forced.pop('logprobs',None)
                reply=adapter.infer(prompts,forced)
            else:reply=infer('baseline' if phase.startswith('repeat') else phase)
            if collector:collector.end(phase,reply)
            return reply
        try:
            try:
                collector=factory(session) if factory else None
                if collector:collector.install()
                scope['outputs']['baseline'] = collector.replies['baseline'] if service is not None and collector else collected('baseline')
                api_values(scope['outputs']['baseline'])
                scorer=None
                if collector:
                    if service is None:
                        scope['outputs']['repeat1']=collected('repeat1')
                        if collector.batch:scope['outputs']['repeat2']=collected('repeat2')
                    scorer=getattr(collector,'score_reference',None)
                    if scorer and service is None:scorer('baseline')
                enable_attempted=True
                control('enable')
                scope['outputs']['fault'] = collected('fault')
                if collector and getattr(collector,'teacher_forcing_required',True):scope['outputs']['fault_tf']=collected('fault_tf')
                if collector and scorer and (service is None or (index==0 and not cross)):scorer('fault')
                scope['observed'] = control('status')
            finally:
                # An uncertain enable is still the adapter's recovery responsibility.
                # If disable raises, retain the binding for explicit recovery.
                if enable_attempted or not getattr(session,'attach_is_read_only',False):
                    scope['disabled'] = control('disable')
                else:
                    scope['cleanup_not_required']='READ_ONLY_ATTACH_ENABLE_NOT_ATTEMPTED'
                    checkpoint(raw)
            scope['outputs']['off'] = collected('off')
            if collector:
                scope['outputs']['health']=collected('health')
                scope['effect_raw']=collector.finish()
        finally:
            # A fault/off HTTP failure must not bypass detach after successful
            # recovery. ProductClient.detach retains its own restoration guard.
            try:
                if 'disabled' in scope:
                    scope['detached'] = control('detach')
            finally:
                if collector:collector.close()
        scope['evidence'] = session.evidence()  # facts + paths into original receipts
        scope['comparison'] = dict(fault=compare(scope['outputs']['baseline'], scope['outputs']['fault']),
                                   off=compare(scope['outputs']['baseline'], scope['outputs']['off']))
        checkpoint(raw)
    return raw


def summarize(raw, raw_bytes):
    require(raw.get('schema') == 'dcat.effect.raw.v1', 'RAW_SCHEMA')
    scopes = raw.get('scopes', [])
    require(len(scopes) == 2 and len({s['owner'] for s in scopes}) == 2, 'TWO_DISTINCT_OWNERS_REQUIRED')
    require(scopes[0]['worker_identity'] == scopes[1]['worker_identity'], 'WORKERS_CHANGED')
    consistency=raw.get('consistency_required',False)
    if consistency:
        require(raw.get('consistency_review',{}).get('status')=='PASSED','TOOL_CONSISTENCY_NOT_PASSED')
        reopen=raw.get('reopen_scope',{})
        require(reopen.get('owner')==scopes[1]['owner'] and reopen.get('worker_identity')==scopes[1]['worker_identity'], 'SAME_OWNER_REOPEN_REQUIRED')
        scopes=scopes+[reopen]
    identity = raw['identity']; tp = identity.get('tp')
    require(type(tp) is int and tp > 0, 'TP_REQUIRED')
    rows = []; issues = []
    from tools.extract_registration_record import DEPLOYMENT
    from demoncat.runtime.vllm_ascend.worker_extension.deployment_identity import registration_identity_issues
    issues.extend(registration_identity_issues(identity))
    issues.extend('IDENTITY_MISSING:' + k for k in DEPLOYMENT if k != 'image_digest' and identity.get(k) is None)
    for s in scopes:
        e = s['evidence']
        require(sorted(r['rank'] for r in e['ranks']) == list(range(tp)), 'EXACT_RANK_SET_REQUIRED')
        packed = []
        for r in sorted(e['ranks'], key=lambda x: x['rank']):
            c = r['counts']
            require(all(type(c.get(k)) is int and c[k] >= 0 for k in COUNTERS), 'EIGHT_COUNTERS_REQUIRED')
            if c['eligible']==0:
                from tools.effect_vocab_guard import validate_guard
                validate_guard(identity.get('mechanism'),c,r)
            else:require(c['failed'] == 0 and c['eligible'] > 0 and c['observed'] >= c['eligible']
                    and c['eligible'] == c['attempted'] == c['applied'] == c['consumed'] == c['restored']
                    and c['changed'] <= c['applied'], 'COUNTER_CONTRADICTION')
            require(r['owner'] == s['owner'] and r.get('request_ids') and r.get('evidence_paths'), 'RANK_OWNER_OR_PROVENANCE_MISSING')
            require(isinstance(r.get('provider_owner'), str) and r['provider_owner'], 'PROVIDER_OWNER_MISSING')
            require(type(r.get('changed_elements')) is int and r['changed_elements'] >= 0, 'CHANGED_ELEMENTS_MISSING')
            require(all(r.get(k) is True for k in ('consumer', 'bytes_restored', 'resources_zero', 'canary_exact')), 'RECOVERY_OR_CONSUMER_UNPROVEN')
            # Raw paths, request IDs and full proofs remain in the hashed original.
            packed.append([r['rank'], *[c[k] for k in COUNTERS], r['changed_elements']])
        f = compare(s['outputs']['baseline'], s['outputs']['fault'])
        off = compare(s['outputs']['baseline'], s['outputs']['off'])
        require(off['exact'], 'OFF_API_NOT_EXACT')
        rows.append(dict(owner=s['owner'], provider_owners=[r.get('provider_owner') for r in sorted(e['ranks'],key=lambda x:x['rank'])], seq=s['controls'], ranks=packed,
                         effect=[f['tokens_changed'], f['top5_changed'], f['text_changed'], f.get('full_logits_changed',e.get('logits_changed'))],
                         recovery=[True, True, True], off_exact=off['exact']))
        guards={str(r['rank']):dict(guard_reason=r['guard_reason'],target_token_ids=r['target_token_ids'])
            for r in e['ranks'] if r['counts']['eligible']==0}
        if guards:
            require(len(guards)==tp-1 and tp==2,'VOCAB_GROUP_MUST_HAVE_ONE_WRITING_RANK')
            rows[-1]['vocab_guards']=guards
    out = dict(schema='dcat.effect.page.v2' if consistency else 'dcat.effect.page.v1', identity=identity, scopes=rows,
               rank_columns=['rank', *COUNTERS, 'changed_elements'],
               effect_columns=['tokens_changed', 'top5_changed', 'text_changed', 'full_logits_changed'],
               recovery_columns=['bytes_restored', 'resources_zero', 'canary_exact'],
               seq_source='HOST_CONTROL_SEQUENCE_NOT_WIRE_RPC_PROOF',
               tool_sha256=raw.get('tool_sha256'),
               original=dict(bytes=len(raw_bytes), sha256=sha(raw_bytes)),
               identity_issues=issues, registration_ready=not issues, qualification_granted=False)
    if consistency:out['consistency_sha256']=sha(canonical(raw['consistency_review']))
    out['extract_sha256'] = sha(canonical(out))
    require(len(canonical(out)) + 1 <= 4096, 'PAGE_EXCEEDS_4096_NO_TRUNCATION')
    return out


def verify(page):
    value = dict(page); digest = value.pop('extract_sha256', None)
    require(sha(canonical(value)) == digest, 'EXTRACT_SHA_MISMATCH')
    require(len(canonical(page)) + 1 <= 4096, 'PAGE_EXCEEDS_4096_NO_TRUNCATION')
    require(page['schema'] in ('dcat.effect.page.v1','dcat.effect.page.v2'), 'PAGE_SCHEMA')
    count=3 if page['schema']=='dcat.effect.page.v2' else 2
    require(len(page['scopes']) == count and len({s['owner'] for s in page['scopes']}) == 2, 'TWO_OWNERS_REQUIRED')
    if count==3:
        require(page['scopes'][1]['owner']==page['scopes'][2]['owner'] and len(page.get('consistency_sha256',''))==64,'SAME_OWNER_REOPEN_REQUIRED')
    require(not set(page['scopes'][0]['provider_owners']).intersection(page['scopes'][1]['provider_owners']), 'PROVIDER_OWNER_REUSED')
    from tools.extract_registration_record import DEPLOYMENT
    from demoncat.runtime.vllm_ascend.worker_extension.deployment_identity import registration_identity_issues
    issues = registration_identity_issues(page['identity'])
    issues.extend('IDENTITY_MISSING:' + k for k in DEPLOYMENT if k != 'image_digest' and page['identity'].get(k) is None)
    require(issues == page['identity_issues'] and page['registration_ready'] == (not issues), 'IDENTITY_CONCLUSION_CONTRADICTORY')
    for s in page['scopes']:
        guards=s.get('vocab_guards',{})
        if guards:
            require(page['identity'].get('mechanism')=='external.row12_lm_head_weight'
                and page['identity']['tp']==2 and len(guards)==1
                and len([r for r in s['ranks'] if r[2]>0])==1,'VOCAB_GROUP_MUST_HAVE_ONE_WRITING_RANK')
        require(len(s['provider_owners'])==page['identity']['tp'] and all(isinstance(x,str) and x for x in s['provider_owners']), 'PROVIDER_OWNER_MISSING')
        require([r[0] for r in s['ranks']] == list(range(page['identity']['tp'])), 'EXACT_RANK_SET_REQUIRED')
        for r in s['ranks']:
            require(len(r) == 10 and all(type(v) is int and v >= 0 for v in r), 'INVALID_COUNTER_ROW')
            _, observed, eligible, attempted, applied, changed, consumed, restored, failed, elements = r
            if eligible==0:
                from tools.effect_vocab_guard import validate_guard
                validate_guard(page['identity'].get('mechanism'),dict(zip(COUNTERS,r[1:9])),s.get('vocab_guards',{}).get(str(r[0]),{}))
            else:require(observed >= eligible > 0 and eligible == attempted == applied == consumed == restored
                    and changed <= applied and failed == 0, 'COUNTER_CONTRADICTION')
        require(s['recovery'] == [True, True, True] and s['off_exact'] is True, 'RECOVERY_UNPROVEN')
    return dict(extract_sha256=digest, integrity_valid=True, registration_ready=page['registration_ready'],
                qualification_granted=False)


def run_negatives(adapter):
    """One deployment-wide run; an authenticated deployment supplies operations.

    Existing enabled session must stay intact on duplicate enable. A final
    cleanup audit is separate from that intermediate assertion.
    """
    rows=[]
    for name in ('missing_permit','unknown_name','already_enabled','repeat_disable'):
        r=adapter.check_negative(name)
        require(r.get('name')==name and r.get('engine_alive') is True, 'NEGATIVE_ENGINE_OR_ASSOCIATION')
        require(r.get('exit_code')==4 and r.get('code'), 'NEGATIVE_EXIT_OR_CODE')
        expected={'already_enabled':'PRODUCT_SESSION_ALREADY_ACTIVE','repeat_disable':'PRODUCT_SESSION_NOT_ACTIVE'}.get(name)
        if expected:require(r['code']==expected,'NEGATIVE_FIXED_CODE_MISMATCH')
        require(r.get('resources_zero_after_cleanup') is True and r.get('positive_control') is True, 'NEGATIVE_CLEANUP_OR_POSITIVE')
        if name=='already_enabled':require(r.get('original_session_unchanged') is True, 'DUPLICATE_ENABLE_CHANGED_SESSION')
        require(r.get('original_receipt_sha256'), 'NEGATIVE_ORIGINAL_SHA_REQUIRED')
        rows.append(r)
    return dict(schema='dcat.effect.negatives.v1',cases=rows,qualification_granted=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--adapter'); p.add_argument('--adapter-sha256'); p.add_argument('--config')
    p.add_argument('--output'); p.add_argument('--verify'); p.add_argument('--summarize')
    p.add_argument('--negatives',action='store_true')
    a = p.parse_args()
    if a.verify:
        print(canonical(verify(json.loads(Path(a.verify).read_bytes()))).decode()); return
    if a.summarize:
        data = Path(a.summarize).read_bytes()
        print(canonical(summarize(json.loads(data), data)).decode()); return
    require(a.adapter and a.adapter_sha256 and a.config and a.output, 'TRUSTED_ADAPTER_CONFIG_OUTPUT_REQUIRED')
    path = Path(a.adapter); require(sha(path.read_bytes()) == a.adapter_sha256, 'ADAPTER_SHA_MISMATCH')
    spec = importlib.util.spec_from_file_location('trusted_effect_adapter', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    config = json.loads(Path(a.config).read_bytes()); target = Path(a.output)
    require(not target.exists(), 'OUTPUT_EXISTS')
    adapter=module.create_adapter(config)
    if a.negatives:
        raw=run_negatives(adapter);data=canonical(raw)+b'\n';target.write_bytes(data)
        print(canonical(dict(schema=raw['schema'],passed=True,original_sha256=sha(data),bytes=len(data))).decode());return
    raw = run(adapter, config['prompts'], temperature=config.get('temperature', 0),
              max_tokens=config.get('max_tokens', 4), checkpoint=lambda value: target.write_bytes(canonical(value) + b'\n'))
    data = canonical(raw) + b'\n'; target.write_bytes(data)
    print(canonical(summarize(raw, data)).decode())


if __name__ == '__main__':
    main()
