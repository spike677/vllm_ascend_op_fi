"""Report observed timing without treating missing r4 measurements as zero."""
import argparse,datetime,hashlib,json
from pathlib import Path

def report(root,output):
    root,output=map(Path,(root,output));load=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    phases=[json.loads(x) for x in (root/'phase-timing.jsonl').read_text().splitlines()]; first={}
    for row in phases:first.setdefault(row['phase'],row)
    start=first['VLLM_STARTING'];vllm=first['VLLM_READY'];host=first['HOST_STARTING']
    rpc=[json.loads(x) for x in (root/'public-rpc-timing.jsonl').read_text().splitlines()]
    configure=[r for r in rpc if r['method']=='demoncat_deployment_control' and r['action']=='configure']
    if len(configure)!=1 or configure[0]['status']!='RETURNED':raise ValueError('SUCCESSFUL_CONFIGURE_TIMING_REQUIRED')
    ready=root/'service/ready.json';ready_at=ready.stat().st_mtime;host_at=datetime.datetime.fromisoformat(host['utc']).timestamp()
    cases={}
    for p in root.glob('row-*/run.json'):
        row=load(p)
        if 'commands' in row:cases[row['mechanism']]=dict(commands=row['commands'],source_run_sha256=sha(p))
    prior=Path('.codex-tmp/b2/r4-concurrency-originals/replay');old=load(prior/'row-18-18_api_half/run.json')
    value=dict(status='OBSERVED_TIMING_NOT_A_CONTROLLED_PERFORMANCE_BENCHMARK',root=str(root),
        configured_items=len(load(root/'source/job.json')['mechanisms']),
        vllm_start_to_ready_seconds=vllm['monotonic']-start['monotonic'],configure_seconds=configure[0]['elapsed_seconds'],
        host_start_to_ready_seconds=ready_at-host_at,host_ready_clock='ready.json original filesystem mtime versus UTC phase log',
        first_list=load(root/'list-timing.json'),second_list=load(root/'second-list-timing.json'),representatives=cases,
        capability_rpc_count=sum(r['method']=='demoncat_capabilities' for r in rpc),
        capability_rpc_seconds=sum(r['elapsed_seconds'] for r in rpc if r['method']=='demoncat_capabilities'),
        r4_comparison=dict(profile='text_1024_tokens4',configured_items=1,commands=[r for r in old['commands'] if r['label'] in ('inject','clean','query')],
            configure_seconds=None,list_first_seconds=None,list_second_seconds=None,
            reason='r4 original did not separately time configure/list; one mechanism versus B.2 36, and r4 inject/clean include recovery canaries. No unmeasured speedup ratio.',
            original_run_sha256=sha(prior/'row-18-18_api_half/run.json')),
        prior_b2_diagnostic=dict(configure_seconds=130.98522125883028,list_tool_timeout_seconds=300,list_success=False,
            source_archive_sha256='c3812c29db859f770a6a6559dfd2eba3d30add8053e2dba7f3f1f27b529b327b'))
    output.write_text(json.dumps(value,indent=2)+'\n');return value

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True);print(json.dumps(report(**vars(p.parse_args()))))
