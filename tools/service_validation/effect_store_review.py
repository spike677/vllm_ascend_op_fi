"""Cold-write/warm-read Store control, without injection or access to a backend."""
import json
import re
import sys
from pathlib import Path
if __package__:
    from . import effect_join as joint
else:
    import importlib.util
    spec=importlib.util.spec_from_file_location('effect_join',Path(__file__).with_name('effect_join.py'))
    joint=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(joint)

check=joint.check


def _binding(lane,span,size,lanes):
    check(type(lane) is list and lane in lanes and type(span) is list and len(span)==2 and
          all(map(joint.natural,span)) and span[0]<span[1] and
          joint.natural(size) and size>0,'STORE_BINDING')
    return tuple(lane),tuple(span),size


def report(raw):
    """Account for each key across retries. A task ending is not a put result."""
    scope=raw['scope']
    cache=raw['cache']
    check(raw['schema']=='effect-store-control.1' and scope['injected'] is False and
          type(scope['instance']) is list and scope['instance'] and all(map(joint.label,scope['instance']))
          and len(set(scope['instance']))==len(scope['instance']) and
          re.fullmatch('[0-9a-f]{64}',scope['configuration']) and
          cache['transport']=='store' and scope['domain']==cache['domain']
          and joint.label(cache['domain']) and joint.label(cache['role']) and
          cache['lanes'] and len({tuple(x) for x in cache['lanes']})==len(cache['lanes'])
          and all(type(k) is list and len(k)==2 and all(map(joint.label,k)) for k in cache['lanes']),
          'STORE_SCOPE')
    problems=set()
    # Match logical writer, extent and byte count. A warm reader can have a
    # different local block address. An SDK key alone is not a layout.
    layouts={}
    writes={}
    latest={}
    trace=[]
    unresolved=set()
    reissued=set()
    repaired=set()
    cursor=0
    attempt=-1
    end=-1
    source=raw['cold']
    check(source['scope']==scope and joint.label(source['source_ref'])
          and source['hit_tokens']==0 and joint.label(source['request']),'COLD_CONTROL')
    for p in raw['puts']:
        check(p['scope']==scope and p['request']==source['request'] and joint.label(p['source_ref'])
              and joint.natural(p['sequence']) and p['sequence']>end
              and joint.natural(p['attempt']) and p['attempt']>attempt,'PUT_ATTEMPT')
        attempt,end=p['attempt'],p['sequence']
        keys=p['keys']
        check(keys and len(set(keys))==len(keys) and all(map(joint.label,keys)) and
              all(joint.natural(p[k]) for k in ('before','after','target')) and
              p['before']==cursor and p['target']>cursor and p['after'] in (cursor,p['target']),
              'PUT_OFFSETS')
        layout=p.get('layout',[])
        if not layout or [x['store_key'] for x in layout]!=keys:
            problems.add('PUT_LAYOUT_UNKNOWN')
        else:
            for rec in layout:
                binding=_binding(rec['lane'],rec['span'],rec['expected_bytes'],cache['lanes'])
                if (layouts.setdefault(rec['store_key'],binding)!=binding or
                        not (cursor<=binding[1][0]<binding[1][1]<=p['target'])):
                    problems.add('PUT_LAYOUT_DRIFT')
        raw_results=p['raw_results']
        returned=(len(keys)==len(raw_results) and all(type(r) is int for r in raw_results))
        if not returned:
            problems.add('PUT_RESULT_COUNT')
        contract=joint.label(cache.get('put_sdk_ref')) and cache.get('put_unit')=='status' and (
            joint.natural(cache.get('put_success_status')))
        if not contract:
            problems.add('PUT_SDK_UNKNOWN')
        results=[]
        for i,key in enumerate(keys):
            value=raw_results[i] if returned else None
            ok=returned and contract and value==cache['put_success_status']
            ended=len(p['put_end'])==len(keys) and p['put_end'][i] is True
            saved=ok and p['task_finished'] is True and ended
            retried=key in unresolved
            if retried:
                reissued.add(key)
                if saved:
                    repaired.add(key)
            results.append(dict(key=key,status=value,success=ok,put_end=ended,reissued=retried))
            latest[key]=ok
            if saved:
                unresolved.discard(key)
                writes[key]=end
            else:
                unresolved.add(key)
                writes.pop(key,None)
        done=all(k in writes for k in keys)
        if not done and p['after']!=cursor:
            problems.add('ADVANCED_ON_FAILURE')
        if p['task_finished'] is not True:
            problems.add('UNFINISHED_PUT')
        if len(p['put_end'])!=len(keys):
            problems.add('PUT_END_COUNT')
        if done and p['after']!=p['target']:
            problems.add('MISSING_SAVE_PROGRESS')
        cursor=p['after']
        n=sum(key in writes for key in keys)
        state=('unknown' if not returned or not contract or p['task_finished'] is not True
               or len(p['put_end'])!=len(keys) else 'complete' if done else
               'partial' if n else 'failed')
        trace.append(dict(attempt=attempt,task_finished=p['task_finished'],keys=results,
                          state=state,offset_advanced=p['after']>p['before'],
                          reissued=sum(r['reissued'] for r in results),
                          unresolved_after=len(unresolved),
                          all_put_end=all(x['put_end'] for x in results),all_saved=done,saved_offset=cursor))
    if not writes or set(latest)!=set(writes) or not cursor:
        problems.add('UNCONFIRMED_WRITE')
    invalid={joint._block(x,cache['domain']) for x in cache['invalidated']}
    reads=[]
    for a in raw['reads']:
        r=a['remote']
        invalid.update(joint._block(x,cache['domain']) for x in r.get('invalidated',[]))
        bad,err=joint._transfer(cache,r)
        invalid.update(bad)
        reads.append((a,err))
    results=[]
    seen=set()
    for a,err in reads:
        r=a['remote']
        e=a['engine']
        check(a['scope']==scope and a['request']==r['request']==e['request'] and
              joint.label(a['request']) and a['request']!=source['request'] and a['request'] not in seen and
              all(joint.label(x['source_ref']) for x in (r,e)),'READ_IDENTITY')
        seen.add(a['request'])
        if not (joint.natural(r.get('tokens')) and joint.natural(e['first']) and
                joint.natural(r['completed_seq']) and r['completed_seq']>end and
                all(d.get('store_key') in writes for d in r['descriptors'])):
            err='READ_WITHOUT_MATCHING_PUT'
        elif not err and any(layouts.get(d['store_key'])!=_binding(
                d['block'][2:4],d['span'],d['expected_bytes'],cache['lanes']) for d in r['descriptors']):
            err='READ_LAYOUT_MISMATCH'
        if not err and not problems:
            kept,err=joint._read(a,scope,cache,invalid,{})
        else:
            kept=0
        results.append(dict(request=a['request'],retained_external_tokens=kept,
                            unconfirmed=sorted(problems|({err} if err else set()))))
    return dict(put_trace=trace,write_issues=sorted(problems),read_trace=results,
                retry=dict(reissued_keys=len(reissued),confirmed_rewrites=len(repaired),
                           unresolved_keys=len(unresolved)),
                verified_reads=sum(r['retained_external_tokens']>0 for r in results),
                control_only=True,qualified=False)


if __name__=='__main__':
    if len(sys.argv)!=2:
        sys.exit('expected store-control.json')
    result=report(json.loads(Path(sys.argv[1]).read_bytes()))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    sys.exit(0 if result['verified_reads'] else 3)
