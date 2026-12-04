"""Render immutable r2/r3 records; verify that display never mutates evidence."""
import copy,hashlib,json
from pathlib import Path
from dcatpfi_tools.presentation import summary
from tools.b1_r3.replay import read
ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201/b1-r4-display-20261204'

def run():
    cases=[]
    for version in ('r2','r3'):
        base=ROOT/('releases/blue-q38-a2-v1-p5-b1-20261204-'+version)/'evidence'
        for folder in sorted(base.glob('*/row-*')):
            if not (folder/'run.json').is_file():continue
            run=json.loads((folder/'run.json').read_bytes());name=run['mechanism'];ops=[]
            for verb in ('show','inject','query','clean'):
                path=folder/(verb+('.json' if version=='r3' else '.stdout'));before=path.read_bytes()
                v=json.loads(before) if version=='r3' else read(path)
                if verb=='clean' and 'audit' not in v:v=dict(v,audit=json.loads((folder/'audit.json').read_bytes()))
                original=copy.deepcopy(v);lines=summary(verb,v,context={'mechanism':name,'output_mode':'script'},marker='/original.json')
                assert v==original and path.read_bytes()==before,'MUTATED_ORIGINAL'
                assert (len(lines)<=5 or lines[0].startswith('[状态未知]')) and lines[-1]=='JSON_FILE=/original.json',(path,lines)
                if verb=='clean':assert '可以继续服务' in '\n'.join(lines),(path,lines)
                if verb=='inject':assert '已开启' in lines[0],(path,lines)
                if verb=='query':assert '算子调用' not in '\n'.join(lines),'UNJOINED_ALL_ORIGIN_COUNTS'
                ops.append(dict(action=verb,path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(before).hexdigest(),lines=lines))
            rp=folder/'measurement-report.json'
            if rp.is_file():
                v=json.loads(rp.read_bytes());original=copy.deepcopy(v);lines=summary('report',v,context={'mechanism':name})
                assert v==original and lines[0]=='效果报告 '+name,(rp,lines)
                ops.append(dict(action='report',path=str(rp.relative_to(ROOT)),sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),lines=lines))
            cases.append(dict(version=version,row=run['row'],mechanism=name,operations=ops))
    assert len(cases)==20,len(cases)
    result=dict(status='PASSED',cases=cases,raw_evidence_unchanged=True,unjoined_business_calls_omitted=True)
    (DOC/'replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('PASS:20 immutable cases; raw evidence unchanged')
if __name__=='__main__':run()
