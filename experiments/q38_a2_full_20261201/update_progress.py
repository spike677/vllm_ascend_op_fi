"""Update development evidence references; never sets final qualification."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/worker_core_v1/q38_a2_full_20261201'
EVIDENCE=ROOT/'experiments/q38_a2_full_20261201'
MAP={
 10:['public-batch-full-proof-review.json'],
 15:['public15-full-proof-review.json'],27:['public15-full-proof-review.json'],
 18:['public18-full-proof-review.json'],30:['public18over4-full-proof-review.json','public18under4-tokenid-proof-review.json'],22:['public22-full-proof-review.json'],39:['public39mr-full-proof-review.json','public39mr-paired-proof-review.json'],
 26:['public26fia-full-proof-review.json'],41:['public41-full-proof-review.json'],
 31:['public31s-full-proof-review.json','public31r-full-proof-review.json'],
 9:['quant-proof-review.json'],37:['quant-proof-review.json'],16:['vision-proof-review.json'],
 32:['visual-more-proof-review.json'],17:['visual-more-proof-review.json','public17-image-effect-proof-review.json'],
 7:['module-first-review.json','module-proof-review.json','outputs-proof-review.json'],19:['outputs-proof-review.json','module-proof-review.json'],
 24:['sampling-proof-review.json'],21:['persistent21-proof-review-r2.json'],12:['persistent12-proof-review.json'],
 38:['p1-38-review-with-negative.json'],20:['conv20-proof-review.json','public20-full-proof-review.json'],2:['persistent2-requant-proof-review.json','persistent2-xor-proof-review.json']}


def main():
    path=DOC/'spec-matrix.json';data=json.loads(path.read_bytes())
    for row in data['rows']:
        row['development_evidence']=[]
        for name in MAP.get(row['row'],[]):
            p=EVIDENCE/name
            if not p.exists():continue
            raw=p.read_bytes();r=json.loads(raw)
            row['development_evidence'].append(dict(path=p.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(raw).hexdigest(),
                status=r.get('status', 'PASSED' if r.get('passed') is True else 'NOT_PASSED'),
                source_manifest_sha256=r.get('source_manifest_sha256'),final_qualification=False))
        if row['development_evidence']:
            row['status']='已有部分命名变体开发证据；最终统一身份未验收'
        if row.get('final_identity_passed'):raise ValueError('THIS_TOOL_CANNOT_EDIT_FORMAL_QUALIFICATION')
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    rows=['# Qwen3.8 A2 完整版 v1：41行规格矩阵','','开发波次通过不等于最终统一身份通过；库行与公共编号不同。原文、来源SHA与逐份审查索引见同名JSON。','','|库行|决定|机制|故障类|当前状态|波次|','|---|---|---|---|---|---|']
    for r in data['rows']:rows.append('|'+ '|'.join(str(v).replace('|',' / ').replace('\n',' ') for v in (r['row'],r['decision'],', '.join(r['mechanisms']) or '—',r['fault_class'],r['status'],r['wave']))+'|')
    (DOC/'spec-matrix.md').write_text('\n'.join(rows)+'\n',encoding='utf8',newline='\n')
    print(json.dumps(dict(rows=len(data['rows']),rows_with_development_evidence=sum(bool(r['development_evidence']) for r in data['rows']),final_identity_passed=sum(r['final_identity_passed'] for r in data['rows']))))
if __name__=='__main__':main()
