"""Read-only API counters; do not install hooks across dcat select/clean."""
import math,time,urllib.request

NAMES=('vllm:request_success_total','vllm:prompt_tokens_total','vllm:generation_tokens_total')

def health(base='http://127.0.0.1:18947'):
    with urllib.request.urlopen(base+'/health',timeout=15) as response:
        result=dict(status=response.status,body=response.read().decode('utf8'))
    if result['status']!=200:raise ValueError('SERVICE_HEALTH_NOT_READY')
    return result

def snapshot(base='http://127.0.0.1:18947'):
    with urllib.request.urlopen(base+'/metrics',timeout=15) as response:
        text=response.read().decode('utf8')
    values={};seen=set()
    for line in text.splitlines():
        if not line or line.startswith('#'):continue
        key,number,*_=line.split();name=key.split('{',1)[0]
        if name not in NAMES:continue
        value=float(number)
        if not math.isfinite(value) or value<0 or key in values:raise ValueError('CONTROL_COUNTER_INVALID')
        values[key]=value;seen.add(name)
    if seen!=set(NAMES):raise ValueError('CONTROL_API_COUNTERS_REQUIRED:'+str(sorted(seen)))
    return dict(counters=values,raw=text)

def unchanged(before):
    # Let completed response statistics reach the API collector. Retain every
    # sample; a later equal sample cannot erase a changed earlier observation.
    samples=[]
    for _ in range(6):
        time.sleep(.25);samples.append(snapshot())
    result=dict(before=before,after=samples,status='PASSED',basis='ACTUAL_API_SUCCESS_PROMPT_GENERATION_COUNTERS')
    if any(s['counters']!=before['counters'] for s in samples):
        result['status']='FAILED_AUTOMATIC_REQUEST_OBSERVED'
    return result
