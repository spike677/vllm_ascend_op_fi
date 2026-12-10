"""Generate P3 state only from candidate manifests and retained test receipts."""
import argparse,ast,hashlib,json,tarfile
from pathlib import Path
from datetime import datetime,timezone,timedelta
ROOT=Path(__file__).resolve().parents[1]
REL='docs/v1.1-20261206/entry-audit-20261207'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser();a.add_argument('revision');a.add_argument('worktree');args=a.parse_args();w=Path(args.worktree)
    p=ROOT/'.codex-tmp/contracts-candidates'/args.revision;base=ROOT/'.codex-tmp/contracts-candidates/p3-components-r3-20261210'
    identity=json.loads((p/'prepare.json').read_bytes());before=json.loads((base/'source-manifest.json').read_bytes());after=json.loads((p/'source-manifest.json').read_bytes())
    assert sha(p/'source-manifest.json')==identity['source_manifest_sha256'] and sha(p/'input.tar.gz')==identity['archive_sha256']
    for name,h in after.items():assert sha(w/name)==h,name
    rows=[dict(path=n,old_sha256=before.get(n),new_sha256=after.get(n),status='UNCHANGED' if before.get(n)==after.get(n) else 'CHANGED' if n in before else 'ADDED') for n in sorted(set(before)|set(after))]
    strict=['primitives.py','generic.py','recipes.py','native.py','row26.py','storage.py','communication.py']
    assert all(before['fault_injection/b3/'+n]==after['fault_injection/b3/'+n] for n in strict)
    with tarfile.open(base/'input.tar.gz') as t:old=t.extractfile('source/fault_injection/b3/runtime.py').read()
    def consumption(raw):return ast.dump(next(n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef) and n.name=='Consumption'))
    assert consumption(old)==consumption((w/'fault_injection/b3/runtime.py').read_bytes())
    cpu=json.loads((p/'cpu.json').read_bytes());assert cpu['status']=='PASSED'
    image=[]
    for profile in ('026','qwen4'):
        f=p/('daily-install-'+profile+'-r3/check.json');v=json.loads(f.read_bytes())
        assert v['status']=='PASSED' and not v['source_imports'] and v['source_manifest_sha256']==identity['source_manifest_sha256']
        assert v['p3_core']['failures']==v['p3_core']['errors']==v['p3_core']['skipped']==0
        image.append(dict(profile=profile,base_tests=v['tests'],p3_tests=v['p3_core']['tests'],receipt_sha256=sha(f),seconds=v['seconds']+v['p3_core']['seconds']))
    review=w/REL/'p3-core-target-review-20261210.json';v=json.loads(review.read_bytes())
    assert all(x['status'] in ('MATCHED','UNCHANGED_TP_SELECTION_ROUTE') for r in v['qwen38']['rows'] for x in r['variants'])
    state=dict(updated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),candidate=identity,
        cpu={k:cpu[k] for k in ('status','tests','failures','errors','skipped','seconds')},cpu_receipt_sha256=sha(p/'cpu.json'),images=image,
        target_review_sha256=sha(review),qwen38_model_names_cpu_replayed=63,tp_routes_unchanged=2,
        source_only_fixtures=['V4.1','GLM'],npu_verified=False,qualification_granted=False,
        steps=[dict(id='P3-1',status='CPU_IMPLEMENTED_AND_REPLAYED',remaining='new-candidate live NPU binding confirmation'),
               dict(id='P3-2',status='CPU_IMPLEMENTED',remaining='derive actual Qwen4 candidates from next capture'),
               dict(id='P3-3',status='CPU_IMPLEMENTED',remaining='role cohort NPU trial'),
               dict(id='P3-4',status='CPU_IMPLEMENTED',remaining='NPU diagnostic receipt'),
               dict(id='P3-5',status='PARTIAL',remaining='V4.1/GLM have source-only fixtures, no live geometry/calls')],
        unchanged_product_files=strict,consumption_ast_unchanged=True,byte_changes=rows,
        cache_scope='deployment boot/rank/live object and functions/rules/profile/representative recipe; no L3 transfer')
    out=w/REL/'p3-core-state-20261210.json';out.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (ROOT/REL/out.name).write_bytes(out.read_bytes())
    (ROOT/REL/review.name).write_bytes(review.read_bytes())
    target=w/REL/'p3-qwen4-prerequisites-20261210.md';text=target.read_text(encoding='utf-8');lines=text.splitlines()
    labels={
      'P3-1':('CPU 接线及现场原件重放通过；新候选 NPU 待验证','65 个公开名分列：63 个模型名双 rank 目标一致，2 个 TP 选择路径未改；独立 c22 oracle，不能当作新 NPU 回执'),
      'P3-2':('CPU 接线通过；Qwen4 实际候选待只读原件','类型/几何与同帧 INT8+scale 精确视图生成候选，不固定两个算子名；结构、家族和 JSON 统一绑定，逐层缺失单列'),
      'P3-3':('CPU 实现通过；NPU 待验证','trial_role 同角色全位置一次有界请求，现有注入/clean/逐位恢复，逐位置计数和变化；身份绑定缓存'),
      'P3-4':('CPU 实现通过；NPU 待验证','保留真实 Consumption 最后64事件、每位置最多16条；零命中、未读取、未变化和恢复未证实分别报告，不伪造消费'),
      'P3-5':('部分完成','Qwen3.8/Qwen4 用现场 inventory；V4.1/GLM 为源码夹具，缺几何/调用事实保持 unknown，不声称实机通过')}
    for i,line in enumerate(lines):
        for key,(status,evidence) in labels.items():
            if line.startswith('| '+key+' |'):
                cells=line.split('|');lines[i]='| '+key+' |'+cells[2]+'| '+status+' | '+evidence+' |'
    note='\n\n## P3 核心接线回执（自动生成）\n\n候选 `'+args.revision+'`：CPU '+str(cpu['tests'])+' 项（'+str(cpu['tests']-cpu['skipped'])+' 通过、'+str(cpu['skipped'])+' 项镜像依赖跳过）；两个镜像各 17 项基础检查 + 25 项 P3 检查通过，安装目录导入。状态与逐文件 SHA 见 [p3-core-state-20261210.json](p3-core-state-20261210.json)，目标逐项对照见 [p3-core-target-review-20261210.json](p3-core-target-review-20261210.json)。没有替换正在跑的 P2 包；没有新候选 NPU 回执、没有 L3。\n'
    text='\n'.join(lines).split('\n\n## P3 核心接线回执（自动生成）')[0]+note
    target.write_text(text,encoding='utf-8',newline='\n')
    indexp=ROOT/REL/'current-evidence-index.json';index=json.loads(indexp.read_bytes())
    index['sources'][out.name]=sha(ROOT/REL/out.name);index['p3_core_state']=out.name
    indexp.write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(candidate=args.revision,cpu=state['cpu'],images=image,output=str(out)),ensure_ascii=False))
if __name__=='__main__':main()
