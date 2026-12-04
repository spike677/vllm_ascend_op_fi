"""Prepare row-number errata; never rewrite released packages or raw evidence."""
import copy,json,re,subprocess,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
BASE='8709c536a0a163f33dc556e0f335f1a31599a5c8'
D='docs/worker_core_v1/q38_a2_full_20261201'
R3='releases/blue-q38-a2-v1-p5-b1-20261204-r3'
def old(path):return subprocess.check_output(['git','cat-file','blob',BASE+':'+path],cwd=ROOT).decode('utf8')
def write(path,text):
 p=ROOT/path;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(text,encoding='utf8',newline='\n')
def dump(path,v):write(path,json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def run():
 ledgers=[]
 for release in ['blue-q38-a2-v1-20261202-rf-p5','blue-q38-a2-v1-p5-a1-20261203','blue-q38-a2-v1-p5-b-20261203']:
  path='releases/'+release+'/registration/41-row-ledger.json';text=old(path);v=json.loads(text)
  rows=v['rows'];chosen=[]
  for r in rows:
   if r.get('row') in (18,30) or r.get('row_id') in (18,30):chosen.append(r)
  # Verify exact mechanism identities in the row records, not file-name numerals.
  assert len(chosen)==2,(path,[r.keys() for r in rows[:1]])
  for r in chosen:
   num=r.get('row',r.get('row_id'));raw=json.dumps(r)
   assert ('18.api_half' in raw) if num==18 else ('18.variance_under4' in raw and '18.variance_over4' in raw)
  ledgers.append(dict(path=path,sha256=hashlib.sha256(text.encode()).hexdigest(),rows=[18,30]))
 plan=json.loads(old(R3+'/demo/typical-rows.json'));original=copy.deepcopy(plan)
 under=next(copy.deepcopy(r) for r in plan['rows'] if r['row']==18)
 over=next(copy.deepcopy(r) for r in plan['rows'] if r['row']==30)
 api=dict(row=18,mechanism='18.api_half',profile='text_1024_tokens4',display='NLL/PPL 与回答对比',status='AWAIT_API_HALF_SCREENSHOT_DEMO',reason='P5-B 已有正式资格；未在 r3 截图版本演示，不能借用方差档原件。')
 under.update(row=30,original_artifact_row=18,source_note='原件目录 row-18 保留，真实机制为库行 30 的 under4。')
 for i,r in enumerate(plan['rows']):
  if r['row']==18:plan['rows'][i]=api
  elif r['row']==30:plan['rows'][i]=under
 plan['additional_variants']=[over];plan['correction']='库行18=api_half；库行30=variance_under4/variance_over4；不改原件或资格。'
 dest=OUT.relative_to(ROOT).as_posix()+'/corrected-demo'
 dump(dest+'/typical-rows.json',plan)
 under_manual=old(D+'/b1-r3-display-20261204/manual/row18.md')
 over_manual=old(D+'/b1-r3-display-20261204/manual/row30.md')
 api_manual=under_manual.replace('18.variance_under4','18.api_half').replace('"max_tokens": 32','"max_tokens": 4')
 api_manual=api_manual.replace('32-token 回答属于沿用 r1 的研究演示；原 4 题测量每题 4 token，不扩大登记资格。','本项每题生成 4 token；P5-B 正式通过与本轮截图实跑分别记录。')
 api_manual=api_manual.replace('profile：','本项尚未在 r3 截图版本演示；请先确认当前部署已配置 `18.api_half`，不可借用方差档 socket 或原件。\n\nprofile：',1)
 corrected_under=under_manual.replace('# 库行 18：','# 库行 30：').replace('manual-row18-','manual-row30-under4-')
 corrected_under=corrected_under.replace('profile：','原件目录 `row-18-18_variance_under4` 仅为历史错标路径；本机制属于库行 30。另一档见 row30-over4.md。\n\nprofile：',1)
 for name,text in [('row18.md',api_manual),('row30.md',corrected_under),('row30-over4.md',over_manual)]:write(dest+'/manual/'+name,text)
 # Current editable documentation is corrected. Frozen release copies are not.
 changed=[]
 for folder in ['b1-r3-display-20261204','b1-r2-product-20261204','b1-r2-manual-start-20261204']:
  for name,text in [('row18.md',api_manual),('row30.md',corrected_under),('row30-over4.md',over_manual)]:
   path=f'{D}/{folder}/manual/{name}'
   if folder!='b1-r3-display-20261204':text='> 2026-12-04 勘误：以下为 r3 路径的后续截图命令；r2 现场任务保持原执行顺序，不据此中途切换。\n\n'+text
   write(path,text);changed.append(path)
 for name in ['inference-report-draft.md','inference-report-final.md','inference-report-live.md']:
  path=D+'/b1-r2-product-20261204/'+name;text=old(path)
  text=text.replace('第 7、14、18、16','第 7、14、30、16').replace('7/14/18/40','7/14/30/40')
  text=text.replace('R18 / 18.variance_under4','R30-under4 / 18.variance_under4').replace('Q38-R18-R2','Q38-R30-UNDER4-R2')
  text='> 行号勘误（2026-12-04）：原“18 / variance_under4”演示归库行 30；库行 18 为 api_half。原件路径和 SHA 不变，已发布副本见勘误索引。\n\n'+text
  text+='\n## 库行 18 补充：18.api_half\n\n已有 P5-B 正式通过记录；r3 截图实跑待完成。不得把库行 30 的乱码或 NLL/PPL 数值写入本项。手动命令见 manual/row18.md。\n'
  write(path,text);changed.append(path)
 for name in ['report-2.2.md','a2-review.md','README.md']:
  path=D+'/b1-r3-display-20261204/'+name;text=old(path)
  text=text.replace('7/14/18','7/14/30').replace('7、14、18','7、14、30').replace('| 18 |','| 30 |')
  text='> 行号勘误：variance_under4 归库行 30；原件目录 row-18 不重命名。api_half 归库行 18，尚未完成本轮截图。\n\n'+text
  write(path,text);changed.append(path)
 report='# 截图报告草稿：库行与题目口径\n\n|库行|机制|本轮展示依据|状态|\n|---|---|---|---|\n|7|external.module_input_gain|截图排序题三轮相同；原4题测量文本变化，ΔNLL=0.0286242|两种题目分别陈述|\n|14|external.row14_int8_token_post|ΔNLL=-0.0801225，PPL比值0.923003|变化不等于退化|\n|18|18.api_half|P5-B正式通过；本轮截图未跑|待手动演示|\n|30|18.variance_under4|原错标18的乱码演示；ΔNLL=10.0419465，PPL比值22,970.0504|只归库行30|\n|30|18.variance_over4|另一命名变体，不能借用under4数值|待对应截图|\n\n原4题测量每题4个token，报告“回答变化”只对应这4题；截图排序题独立记录。原件目录名和内部历史row字段不重写，用机制名与三份41行台账校正展示标签。\n'
 write(dest+'/report-draft.md',report)
 # Full reference inventory includes frozen releases, text sources and old tools.
 paths=subprocess.check_output(['git','ls-tree','-r','--name-only',BASE],cwd=ROOT).decode().splitlines();inventory=[]
 for path in paths:
  if not path.startswith(('docs/','releases/','tools/')) or not path.endswith(('.md','.json','.py')):continue
  if not any(x in path for x in ['typical-rows','manual','screenshot','report','b1-r3','b1_r3','b1-r2','b1_r2','per-row-demo','a2-review','demo.py']):continue
  text=old(path)
  if '18.variance_under4' not in text and not re.search(r'7[/、,， ]+14[/、,， ]+18',text):continue
  line_hits=[dict(line=n,text=l[:220]) for n,l in enumerate(text.splitlines(),1) if ('18.variance_under4' in l or re.search(r'7[/、,， ]+14[/、,， ]+18',l))]
  if 'cli-output-preview' in path:continue
  inventory.append(dict(path=path,sha256=hashlib.sha256(text.encode()).hexdigest(),handling='FROZEN_REFERENCE_KEEP_BYTES' if path.startswith('releases/') else 'EDITABLE_CORRECTED' if path in changed else 'HISTORICAL_REFERENCE_USE_ERRATA',hits=line_hits))
 dump(dest+'/row-mapping.json',dict(ledgers=ledgers,mapping={'18':['18.api_half'],'30':['18.variance_under4','18.variance_over4']},original_plan=R3+'/demo/typical-rows.json',original_plan_sha256=hashlib.sha256(old(R3+'/demo/typical-rows.json').encode()).hexdigest()))
 dump(OUT.relative_to(ROOT).as_posix()+'/affected-files.json',dict(base=BASE,changed_current_docs=changed,references=inventory))
 md=['# 库行 18 / 30 勘误','','三份 41 行台账一致：18 → `18.api_half`；30 → `18.variance_under4`、`18.variance_over4`。旧乱码演示归 30，不能作为 18 的截图证据。','','[修正典型清单](corrected-demo/typical-rows.json) · [18 手动命令](corrected-demo/manual/row18.md) · [30 under4](corrected-demo/manual/row30.md) · [30 over4](corrected-demo/manual/row30-over4.md) · [报告草稿](corrected-demo/report-draft.md)','','已发布 ZIP、标签、LATEST、demo-freeze 与原始证据全部保持字节不变。本勘误覆盖已发布的说明副本；旧原件路径 row-18 只作来源标识。以下清单包含全部检出的相关引用，历史引用不一概认定为机制实现错误。具体行号与 SHA 见 affected-files.json。','','|文件|处理|','|---|---|']
 md += ['|'+r['path']+'|'+r['handling']+'|' for r in inventory]
 write(OUT.relative_to(ROOT).as_posix()+'/row-number-errata.md','\n'.join(md)+'\n')
 print(json.dumps(dict(ledgers=len(ledgers),current_docs=len(changed),references=len(inventory))))
if __name__=='__main__':run()
