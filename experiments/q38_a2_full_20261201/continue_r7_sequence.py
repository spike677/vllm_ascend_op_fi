"""Resume the approved R7 sequence; stop on failure, preserve every original.

No retry, product mutation, or qualification is performed here. Each completed
window must pass the existing full evidence reviewer before advancing.
"""
import argparse,json,subprocess,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]

def emit(**value):print(json.dumps(value,ensure_ascii=False),flush=True)

def run(pilot_root,label,provenance,candidate,formal_directory,semantic_index):
    out=HERE/'evidence'/('R7-sequence-'+label);out.mkdir(exist_ok=False)
    state=dict(status='RUNNING',windows=[]);path=out/'state.json'
    def save():
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf8');temp.replace(path)
    def command(args,log):
        with log.open('w',encoding='utf8') as stream:
            p=subprocess.Popen([sys.executable,'-X','utf8',*args],cwd=REPO,stdout=stream,stderr=subprocess.STDOUT)
            while p.poll() is None:time.sleep(5)
        if p.returncode:raise RuntimeError('LOCAL_STEP_FAILED:'+str(log)+':'+str(p.returncode))
        return log.read_text(encoding='utf8')
    def wait_window(root):
        code="from pathlib import Path\nimport json\np=Path("+repr(root)+")/'summary.json'\nprint(p.read_text() if p.exists() else '{}')\n"
        while True:
            p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
            if p.returncode:raise RuntimeError('REMOTE_STATE_UNAVAILABLE:'+p.stderr.decode(errors='replace'))
            summary=json.loads(p.stdout)
            if summary:
                if summary.get('isolation_removed') is not True or not summary.get('results') or any(r.get('exit_code')!=0 for r in summary['results']):
                    raise RuntimeError('WINDOW_FAILED:'+root+':'+json.dumps(summary))
                return summary
            time.sleep(30)
    common=['--implementation',str(provenance),
            '--native-directory',str(HERE/'evidence/native-freeze-1796197060600190400'),
            '--installed-candidate',str(candidate),
            '--formal-directory',str(formal_directory)]
    plan=[('pilot','cross_text','report.json'),('text36','cross_text','report.json'),
          ('batch','cross_batch','product_http.json'),('rope8k','cross_rope8k','report.json'),
          ('vision','cross_vision','report.json'),('communication','cross_communication','report.json')]
    try:
        save()
        for name,case,report in plan:
            if name=='pilot':root=pilot_root
            else:
                raw=command([str(HERE/'start_p1.py'),'--cases',case,*common],out/(name+'-launch.log'))
                root=json.loads(raw.strip().splitlines()[-1])['root']
            item=dict(name=name,case=case,root=root,status='RUNNING');state['windows'].append(item);save();emit(**item)
            item['summary']=wait_window(root);item['status']='REVIEWING';save();emit(**item)
            review_label=label+'-'+name
            command([str(HERE/'review_r7_window.py'),root+'/'+case+'/evidence',review_label,
                     '--report-name',report,'--semantic-index',str(semantic_index)],out/(name+'-review.log'))
            reviewed=json.loads((HERE/'evidence'/('R7-'+review_label)/'review.json').read_bytes())
            expected={'pilot':3,'text36':36,'batch':1,'rope8k':1,'vision':9,'communication':2}[name]
            if reviewed.get('status')!='R7_WINDOW_FINAL_CHAINS_VERIFIED' or len(reviewed['items'])!=expected:
                raise RuntimeError('REVIEW_COUNT_MISMATCH:'+name)
            item.update(status='VERIFIED',review=str(HERE/'evidence'/('R7-'+review_label)/'review.json'),count=expected);save();emit(**item)
        raw=command([str(HERE/'start_p1.py'),'--cases','cross_text','--formal-large-smoke',*common],out/'large-launch.log')
        root=json.loads(raw.strip().splitlines()[-1])['root'];item=dict(name='large',root=root,status='RUNNING');state['windows'].append(item);save();emit(**item)
        item.update(summary=wait_window(root),status='WINDOW_COMPLETE_REVIEW_PENDING');save()
        state['status']='ALL_WINDOWS_COMPLETE_P5_B_REVIEW_PENDING';save();emit(status=state['status'],state=str(path))
    except BaseException as error:
        state.update(status='STOPPED_REVIEW_REQUIRED',error=repr(error));save();emit(status=state['status'],error=repr(error));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot-root',required=True);p.add_argument('--label',required=True)
    for key in ('provenance','candidate','formal-directory','semantic-index'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(**vars(a))
