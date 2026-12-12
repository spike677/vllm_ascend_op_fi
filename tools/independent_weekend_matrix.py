"""Score chronological first trials separately from post-repair coverage."""
import json, hashlib
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def matrix(rows):
    data={s:Counter() for s in ('EXPECTED_OPEN','EXPECTED_CLOSED','DYNAMIC_BRANCH')}
    causes=Counter(); names=set()
    for r in rows:
        n=r['internal_name'];assert n not in names;names.add(n)
        pred=r['prediction'];out=r['outcome']
        assert out in ('PASSED','FAILED','REFUSED_BEFORE_ARM','UNRESOLVED','NOT_OBSERVED')
        data[pred][out]+=1
        if (pred=='EXPECTED_OPEN' and out in ('FAILED','REFUSED_BEFORE_ARM')) or (pred=='EXPECTED_CLOSED' and out=='PASSED'):
            cause=r.get('cause')
            causes[{'predictor_rule':'knowledge','component_specification':'knowledge','adapter_defect':'implementation','environment_difference':'environment'}.get(cause,'unattributed')]+=1
    a=data['EXPECTED_OPEN'];c=data['EXPECTED_CLOSED']
    den=a['PASSED']+a['FAILED']+a['REFUSED_BEFORE_ARM']+c['PASSED']
    return dict(matrix=data,excluded_shared_refusals=c['REFUSED_BEFORE_ARM'],correct=a['PASSED'],denominator=den,
                agreement=a['PASSED']/den if den else None,causes=causes)
def main():
    output={};lines=['# 首次预测与修复后覆盖率','','按内部变体逐项取最早一次结果。预计不可开且由同一准入拒绝的项不计分。未完成、未观察及动态分支单列。诊断抽样另报，不能外推为全部关闭项的准确率。','','| 组合 | 预测 | 通过 | 失败 | 改写前拒绝 | 未完成 | 首次可判定项通过率 |','|---|---|---:|---:|---:|---:|---:|']
    after=[];causes=[]
    for model in ('v2lite','glm'):
        for profile in ('026','qwen4'):
            key=model+'-'+profile;f=P/(key+'-v3-score.json');d=json.loads(f.read_bytes())
            for group,index in [('first_attempt',0),('latest_reviewed_attempt',-1)]:
                for r in d[group]['rows']:
                    x=d['history'][r['internal_name']][index]
                    assert x['receipt_sha256']==r['receipt_sha256'] and x['status']==r['outcome']
            index=json.loads((P/'first-attribution-index.json').read_bytes())
            for r in d['first_attempt']['rows']:
                if r.get('cause')=='not_yet_attributed':
                    match=[z for z in index if z['combination']==key and z['variant']==r['internal_name'] and z['sha256']==r['receipt_sha256']]
                    if match:
                        z,=match
                        r['cause']=z['cause']
            first=matrix(d['first_attempt']['rows']);last=matrix(d['latest_reviewed_attempt']['rows'])
            del last['agreement'],last['correct'],last['denominator']
            last['passed']=sum(c['PASSED'] for c in last['matrix'].values());last['observed']=d['latest_reviewed_attempt']['counts']['observed']
            output[key]=dict(first=first,post_repair=last,input_sha256=sha(f))
            for pred,label in [('EXPECTED_OPEN','可开'),('EXPECTED_CLOSED','不可开')]:
                m=first['matrix'][pred];ratio=f"{first['correct']}/{first['denominator']} ({first['agreement']:.1%})" if label=='可开' else '共享拒绝不计分'
                lines.append(f"| {key} | {label} | {m['PASSED']} | {m['FAILED']} | {m['REFUSED_BEFORE_ARM']} | {m['UNRESOLVED']} | {ratio} |")
            after.append(f"| {key} | {last['passed']}/{last['observed']} |")
            for label,rec in [('首次',first),('修复后',last)]:
                c=rec['causes'];causes.append(f"| {key} | {label} | {c['knowledge']} | {c['implementation']} | {c['environment']} | {c['unattributed']} |")
    lines+=['','| 组合 | 修复后通过数 / 已观察 |','|---|---:|']+after+['','| 组合 | 口径 | 规格或规则 | 适配器 | 环境 | 待定 |','|---|---|---:|---:|---:|---:|']+causes
    (P/'independent-matrix.json').write_text(json.dumps(output,indent=2)+'\n')
    (P/'independent-matrix.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':main()
