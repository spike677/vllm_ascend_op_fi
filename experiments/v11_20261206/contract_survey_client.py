"""Portable readonly client. Never configures, enables, cleans or stops a service."""
import argparse
import hashlib
import json
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()

def call(base,path,payload=None,timeout=180):
    request=urllib.request.Request(base+path,data=None if payload is None else json.dumps(payload).encode(),
                                   headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise RuntimeError('READONLY_HTTP_ERROR:'+error.read().decode(errors='replace')) from error

def collect(base,output,members,request_file=None):
    url=urllib.parse.urlparse(base)
    if url.scheme!='http' or url.hostname not in ('127.0.0.1','localhost','::1'):
        raise ValueError('READONLY_LOOPBACK_URL_REQUIRED')
    if not members or len(members)!=len(set(members)) or any(type(x) is not int or x<0 for x in members):
        raise ValueError('READONLY_ACTUAL_MEMBERS_REQUIRED')
    output=pathlib.Path(output);output.mkdir(parents=True,exist_ok=False)
    def save(name,value):
        (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    state=dict(status='RUNNING',read_only=True,injection_allowed=False,members=members)
    save('state.json',state)
    started=False
    try:
        report=call(base,'/v11/contracts');save('survey.json',report)
        if report.get('status')!='READONLY_COMPLETE' or report.get('members')!=members:
            raise ValueError('READONLY_GROUP_REPORT_INCOMPLETE')
        state.update(report_scope='readonly_observation_coverage',name_states=report['name_states'],
                     live_binding_not_attempted=True,
                     observation_coverage=dict(actual_forward_observed=False,per_rank={}))
        if request_file:
            params=json.loads(pathlib.Path(request_file).read_bytes());save('request.json',params)
            if params.get('stream') or params.get('max_tokens') not in (1,4,8):
                raise ValueError('READONLY_BOUNDED_NONSTREAM_REQUEST_REQUIRED')
            save('warmup.json',call(base,'/v1/completions',params))
            baseline=call(base,'/v1/completions',params);save('baseline.json',baseline)
            # A partially successful start must still go through stop, so a
            # rank-local rejection never silently leaves a temporary observer.
            started=True
            start=call(base,'/v11/contracts/capture/start',dict(max_events=100000,max_bytes=128*1024*1024))
            save('capture-start.json',start)
            observed=call(base,'/v1/completions',params,timeout=300);save('observed.json',observed)
            stop=call(base,'/v11/contracts/capture/stop',{});save('capture-stop.json',stop);started=False
            if sorted(r['rank'] for r in stop['ranks'])!=sorted(members) or not all(r['complete'] for r in stop['ranks']):
                raise ValueError('READONLY_CAPTURE_INCOMPLETE')
            totals={r['rank']:r['total_events'] for r in stop['ranks']}
            coverage={rank:dict(modules=set(),schemas=set(),frames=set()) for rank in members}
            for cursor in range(0,max(totals.values()),128):
                page=call(base,'/v11/contracts/capture/page',dict(rank_cursors={str(r):min(cursor,n) for r,n in totals.items()},limit=128))
                for rank in page['ranks']:
                    if fingerprint({k:v for k,v in rank.items() if k!='sha256'})!=rank['sha256']:
                        raise ValueError('READONLY_CAPTURE_PAGE_SHA')
                    seen=coverage[rank['rank']]
                    for event in rank['events']:
                        if event['kind']=='module_output':seen['modules'].add(event['site'])
                        elif event['kind']=='operator':seen['schemas'].add(event['schema'])
                        elif event['kind']=='frame_begin':seen['frames'].add(event['frame'])
                save('capture-page-%06d.json'%cursor,page)
            restored=call(base,'/v1/completions',params);save('restored.json',restored)
            after=call(base,'/v11/contracts');save('survey-after.json',after)
            if not baseline['choices']==observed['choices']==restored['choices']:
                raise ValueError('READONLY_COMPLETION_OR_LOGPROB_CHANGED')
            if any(a['model_capabilities']!=b['model_capabilities'] for a,b in zip(report['ranks'],after['ranks'])):
                raise ValueError('READONLY_METHOD_OR_MODEL_CHANGED')
            state.update(capture_events=totals,method_identity_restored=True,completion_exact=True)
            state['observation_coverage']=dict(actual_forward_observed=True,
                per_rank={str(rank):dict(module_sites=len(v['modules']),operator_schemas=len(v['schemas']),
                    execution_frames=len(v['frames'])) for rank,v in coverage.items()},
                contract_assessment='Use offline assessor with the recorded A2 reference; no live binding grant')
        state['status']='READONLY_COMPLETE'
    except Exception as error:
        state.update(status='FAILED',error=type(error).__name__+':'+str(error))
    finally:
        if started:
            try:save('capture-emergency-stop.json',call(base,'/v11/contracts/capture/stop',{}))
            except Exception as error:state['observer_removal_unproven']=str(error)
        save('state.json',state)
        manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
        save('SHA256SUMS.json',manifest)
    return state

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--url',required=True);p.add_argument('--output',required=True)
    p.add_argument('--members',required=True,help='actual global TP members as a JSON list')
    p.add_argument('--request-json');args=p.parse_args()
    result=collect(args.url,args.output,json.loads(args.members),args.request_json)
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(result['status']!='READONLY_COMPLETE')
