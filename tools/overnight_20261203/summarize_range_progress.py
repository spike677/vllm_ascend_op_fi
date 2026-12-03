import json,sys
from pathlib import Path
from datetime import datetime,timezone
sys.path.insert(0,'tools/overnight_20261203')
from range_plan import representatives,scenarios
base=Path('docs/worker_core_v1/q38_a2_full_20261201')
registry=json.loads(Path('releases/blue-q38-a2-v1-p5-b1-20261203/registration/formal-registry.json').read_bytes())
completed={}
visual_block_path=base/'night-vision-technical-block-20261204.json'
visual_block=json.loads(visual_block_path.read_bytes()) if visual_block_path.exists() else None
for p in sorted(base.glob('night-range-window*-review-20261204.json')):
 if json.loads(p.read_bytes())['archive_sha256']=='47caf75451be39df207644e53cf06051c5573d67073fbd3af5ed9ee1dde29309':continue
 for item in json.loads(p.read_bytes())['items']:
  key=(item['mechanism'],item['scenario']);assert key not in completed,key
  completed[key]=dict(item,review_document=p.name)
rows=[]
for item in representatives(registry):
 row=dict(item,scenarios={})
 for scenario in scenarios():
  key=(item['mechanism'],scenario['name']);r=completed.get(key)
  if r is None:
   state=dict(status='PENDING_INDEPENDENT_REVIEW')
   if item['profile']=='vision' and visual_block:
    state=dict(status='BLOCKED_TECHNICAL_IDENTITY_NOT_RUN',evidence=visual_block_path.name)
  else:
   effect='UNKNOWN' if not r.get('effects') or any(x is None for x in r['effects']) else ('OBSERVED' if any(r['effects']) else 'NOT_OBSERVED')
   state=dict(status=r['review'],interface_effect=effect,review_document=r['review_document'],source=r['source'],source_sha256=r['sha256'],issues=r.get('issues',[]))
   if r.get('observation_kind')=='STRUCTURED_REFUSAL_NO_INJECTION':
    state['status']='STRUCTURED_REFUSAL_REVIEWED';state['refusal_codes']=r['refusal_codes']
   if key==('external.row24_exponential_noise','long_prompt'):
    state['status']='INVALID_SAMPLER_STIMULUS';state['reason']='temperature=0; published sampler requires positive temperature; correct-stimulus long case unmeasured'
  row['scenarios'][scenario['name']]=state
 rows.append(row)
out=dict(schema='dcat.night.range.progress.v1',updated_at=datetime.now(timezone.utc).isoformat(),items=rows,total_planned_scenarios=sum(len(r['scenarios']) for r in rows),independently_reviewed_cases=len(completed),qualification_granted=False)
(base/'night-range-progress-20261204.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
labels={'PENDING_INDEPENDENT_REVIEW':'待测/待复核','OBSERVATION_REVIEWED':'复核完成','ISSUES_RECORDED':'失败已记录','INVALID_SAMPLER_STIMULUS':'刺激无效','STRUCTURED_REFUSAL_REVIEWED':'范围拒绝（未注入）','BLOCKED_TECHNICAL_IDENTITY_NOT_RUN':'技术身份阻塞，未测'}
lines=['# 范围观察逐项进度（不改变资格）','', '仅由已封存原件的独立复核汇总；运行中的场景以 overnight-state 为准。复核完成不必然代表接口效果可见。','', '| 代表项 | profile | 长输入 | 256 token | 双提交 |','|---|---|---|---|---|']
for r in rows:
 values=[]
 for scenario in scenarios():
  a=r['scenarios'][scenario['name']];text=labels[a['status']]
  if a['status']=='OBSERVATION_REVIEWED':text+='，接口'+('有变化' if a['interface_effect']=='OBSERVED' else '无变化' if a['interface_effect']=='NOT_OBSERVED' else '未知')
  values.append(text)
 lines.append('| '+r['mechanism']+' | '+r['profile']+' | '+' | '.join(values)+' |')
lines+=['','普通/持久文本的双提交被宿主串行化，不当作模型级并行；B8按匹配并发对照单列。完整SHA与证据索引见同名JSON。']
(base/'night-range-progress-20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps(dict(representatives=len(rows),cases=len(completed))))
