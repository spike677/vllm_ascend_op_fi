"""Build the four-part report from immutable receipts, tensor comparisons and mix chains."""
import argparse,hashlib,json,math,copy
from pathlib import Path
HERE=Path(__file__).resolve().parent

def digest(p):return dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def load(p):return json.loads(p.read_bytes())
def safe(v):
 if isinstance(v,float) and not math.isfinite(v):return 'NaN' if math.isnan(v) else '+Inf' if v>0 else '-Inf'
 if isinstance(v,dict):return {k:safe(x) for k,x in v.items()}
 if isinstance(v,list):return [safe(x) for x in v]
 return v
def block(v):return ['```json',json.dumps(safe(v),ensure_ascii=False,indent=2),'```','']
def choice(x,research):return x if research else x['choices'][0]
def first_diff(a,b):
 return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b))+1 if len(a)!=len(b) else None)

def main():
 parser=argparse.ArgumentParser()
 for c in ('c1','c2','c3'):parser.add_argument('--'+c,required=True)
 a=parser.parse_args();cases=[]
 token_decoding=load(HERE/'token-decoding.json')['tokens']
 labels=[('C1',a.c1,'18.variance_under4','合格 norm 输出完整区域 gain=2；含融合 Q/K norm','乱码片段'),('C2',a.c2,'39.output_proxy','每次合格 BF16 投影输出的最后一行一个元素写 +Inf','重复 !'),('C3',a.c3,'15 alias ND（研究）','layer31 output 真实视图写入改向 → 原 base → gate → o_proj','正确前缀后接重复 !')]
 for label,h,mechanism,site,category in labels:
  r=load(HERE/'evidence'/h/'evidence/report.json');research=label=='C3';rows={x['stage']:x for x in r['runs']}
  ok=r['status']=='COMPLETED_PENDING_REVIEW'
  steps=r.get('capture_steps',2);suffix='prefill-decode'+str(steps-1)
  item=dict(label=label,attempt=h,mechanism=mechanism,site=site,category=category,report=r,rows=rows,research=research,success=ok,capture_steps=steps,suffix=suffix)
  if ok:
   item['review']=load(HERE/'artifacts'/(h+'-review.json'));assert item['review']['passed']
   item['effects']=load(HERE/'artifacts'/(h+'-tensor-effects.json'))
   item['chains']=load(HERE/'artifacts'/(h+'-msprobe-mix-'+suffix+'.chains.json'))
   item['first_diff']=[first_diff(choice(n,research)['token_ids'],choice(f,research)['token_ids']) for n,f in zip(rows['baseline']['outputs'],rows['fault']['outputs'])]
   if research:
    assert len(r['abnormal_questions'])>=6 and item['first_diff'][7]<=steps
   else:assert all(x in (1,2) for x in item['first_diff'])
  cases.append(item)
 text=['# Qwen3.8 三个推理异常案例（2026-12-01）','',
 '仅验证 BLUE_COMBINATION：124 A2 / Ascend910B4，Qwen3.8-27B-W8A8 社区权重，vLLM-Ascend 0.26.0rc1 / CANN 9.1，TP2，物理卡 2/5。不代表 A3。C1/C2 是 4-token 产品案例；C3 是 512-token 研究 ND 别名断开语义，不是历史 NZ 私有格式机制的原样复现。','',
 '确定性条件：InprocClient、mp、eager、prefix cache off、async scheduling off、temperature=0、seed=42、logprobs=5；预热必须连续两次输出全有限且完整 hidden/logits 逐位一致。通过项均完成同组 Worker 两个 owner；未通过尝试单独注明。C3 owner 是排空边界上的研究逻辑 owner，不构成 ProductClient 产品资格。','',
 'msprobe 只交付 baseline 与 fault：statistics + mix，全模型 64 层，rank 0/1。C1/C2 采 prefill 与 decode1，step 0–7 为 baseline、8–15 为 fault。C3 按新决定保留原八请求批次，采 prefill、decode1、decode2；若目标异常更晚，需延伸并记录。C3 的前半 steps 为 baseline、后半为 fault，顺序均为 prefill 后逐 decode。off/health 不采统计，完整生成照常跑完。','',
 '**透明性、故障效果、恢复是三个独立结论。** 有限 logits 不证明效果，也不证明正常。完整张量哈希和逐元素计算用于数值证据；mix 的 Max/Min/Mean/Norm 用于统计层面的定位，不等同于逐元素首差异。全局临时区或观察/注入工具的统计差异不自动等于模型故障根因。','',
 '| 案例 | 注入点 | 异常类别 | 首个不同 token（从 1 起） | 统计首差异 | 恢复 |','|---|---|---|---|---|---|']
 for c in cases:
  if not c['success']:text.append(f"| {c['label']} | {c['site']} | 单题未复现文本异常，采集不交付 | 无 | {c['report'].get('error')} | 未完成 |");continue
  first=c['chains']['ranks'][0]['forwards'][0]
  difference=('原第8题：'+str(c['first_diff'][7])+'；其余保留批次上下文') if c['research'] and len(c['first_diff'])==8 else str(c['first_diff'])
  text.append(f"| {c['label']} | {c['site']} | {c['category']} | {difference} | rank0 prefill `{first['first_changed']}`，{first['first_changed_location']}；目标链 `{first['first_changed_causal_chain']}`；完整逐 rank/步见下文 | 精确 |")
 text+=['','层为 null 表示没有从 construct 中定位到编号层；例如 embedding 位于第 0 层之前。不得把 null 猜成层 0。','']
 delivery=[]
 for c in cases:
  h=c['attempt'];research=c['research'];r=c['report'];rows=c['rows']
  text += [f"## {c['label']} {c['mechanism']}",'',c['site'],'']
  if not c['success']:
   diagnostic=load(HERE/'artifacts'/(h+'-rejected-case.json'))
   text += ['本次不交付采集件：'+r.get('error','未完成'),'','仅第 8 题单独运行时，baseline 与 fault 都生成正确排序；不是只凭“有限”判为未复现，而是逐 token 的完整文本也没有异常。原 g22 是八题一起提交，当前是一题；批次/请求上下文依赖只是候选解释，尚未定位底层原因。不能把原 B8 通过结果借给本次单题。','',
            f'[失败诊断及原件 SHA](artifacts/{h}-rejected-case.json)。失败 ZIP 和完整张量仍只留在 ignored 原件目录，不进入通过交付件。','',
            '### (a) 故障效果：已有命中，不等于文本异常','']+block(dict(effects=diagnostic['effects'],consumers=diagnostic['consumers']))
   text += ['### (b) 推理输出','']
   for phase in ('baseline','fault'):
    output=diagnostic['outputs'][phase][0]
    decorated=[{token:dict(value,decoded_single_token=token_decoding[token]['decoded_single_token'],vocabulary_token=token_decoding[token]['vocabulary_token']) for token,value in step.items()} for step in output['top5']]
    text+=block(dict(phase=phase,prompt=r['tasks'][0][0],text=output['text'],token_ids=output['token_ids'],top5_each_generated_token=decorated,first_different_token=None))
   text+=['### (c) 恢复','', '未完成。严格历史异常守卫在 fault 结束后拒绝，尚未运行第二 owner、off、health。fault 边界的 alias 资源已清零，隔离容器退出，但这不能替代 off/health 完整张量恢复验收。','',
          '### (d) 观察器透明性','', 'baseline 的完整 hidden/logits 逐位一致；fault 的开/关采集对照尚未完成，不能判为透明。','']
   delivery.append(dict(case=c['label'],attempt=h,success=False,error=r.get('error'),reason='Selected single request no longer reproduces the accepted g22 abnormal answer'));continue
  suffix=c['suffix'];z=HERE/'artifacts'/(h+'-msprobe-mix-'+suffix+'.zip');delivery.append(dict(case=c['label'],attempt=h,success=True,zip_path=z.name,zip=digest(z),coverage=c['review']['coverage']))
  text += [f"运行 `{h}`。[统计 ZIP](artifacts/{z.name})：{z.stat().st_size:,} bytes；SHA256 `{digest(z)['sha256']}`。",'',
           '### (a) 故障效果：fault 相对 baseline','',
           f"[完整张量逐元素计算](artifacts/{h}-tensor-effects.json) · [双 rank 统计链](artifacts/{h}-msprobe-mix-{suffix}.chains.json)。",'',
           'hidden 指 compute_logits 的完整输入 sample_hidden_states；另保存 full_hidden（所有 prompt 行）。下表直接读取保存的完整张量，未使用抽样或哈希推算。遇到 NaN/Inf，整体最大/平均绝对差记 null，另列有限元素对上的误差；null 绝不表示零。','',
           '| rank / 请求 / 步 | 张量 | 数值变化元素 | 字节变化元素 | 最大绝对差 | 平均绝对差 | baseline NaN/+Inf/-Inf | fault NaN/+Inf/-Inf |','|---|---|---|---|---|---|---|---|']
  for x in c['effects']['effects']:
   if x['tensor']=='full_hidden':continue
   text.append(f"| {x['rank']} / {x['request_index']+1} / {x['forward_kind']} | {x['tensor']} | {x['changed_elements']} | {x['bit_changed_elements']} | {x['max_abs_diff']} | {x['mean_abs_diff']} | {x['normal_nonfinite']} | {x['fault_nonfinite']} |")
  text+=['']
  for rank in c['chains']['ranks']:
   text += [f"#### rank {rank['rank']}：统计定位与消费者链",'', '| 请求 / 步 | baseline / fault 节点数 | 首差异节点 / 层 | 首非有限统计 | 目标链首非有限 |','|---|---|---|---|---|']
   for f in rank['forwards']:
    request_label='原8题批次整体' if research and len(rows['baseline']['outputs'])==8 else f['request_index']+1
    text.append(f"| {request_label} / {f['forward_kind']} | {f['nodes']} | `{f['first_changed']}` / {f['first_changed_location']} | `{f['first_nonfinite_summary']}` | `{f['first_nonfinite_causal_chain']}` |")
   text+=['','所有采集步的链完整保留在 chains JSON；下表展示第一采集窗口的注入点、真实消费者、后续层、最终 norm 和 logits。C3 是八请求整体统计，不能据此声称第8题单独的节点首差异；其单题 hidden/logits 指标按实际调度 request ID 拆行计算。每格为 Max / Min / Mean / Norm。API 返回统计可能早于后置改写；实际改写和消费者读取另由 review 的 consumer_evidence 证明。','', '| 步 / 节点角色 | 节点 / 张量字段 | baseline | fault |','|---|---|---|---|']
   for f in rank['forwards'][:c['capture_steps']]:
    for x in f['chain']:
     fields=x['normal'];prefer='/input_args/0' if 'consumer' in x['role'] else '/output'
     key=next((k for k in fields if k.startswith(prefer)),next(iter(fields),None))
     if key is None:continue
     def metrics(phase):return ' / '.join(str(safe(x[phase].get(key,{}).get(k))) for k in ('Max','Min','Mean','Norm'))
     text.append(f"| {f['forward_kind']} / {x['role']} | `{x['node']}` / `{key}` | {metrics('normal')} | {metrics('fault')} |")
   text+=['']
  text+=['### (b) 推理输出：fault 相对 baseline','', 'top-5 以 token ID 为键，同时保留服务端增量解码文本、单 token 解码和词表 token。UTF-8 字节片段的增量文本可能为空；单 token 解码可能是替换符，不把它误当成缺失字段。','']
  prompts=[x[0] for x in r['tasks']] if research else r['prompts']
  complete_outputs=[]
  if research:text += [f"全部八题每一步的完整 top-5 与解码见 [输出证据](artifacts/{h}-output-evidence.json)；下方保留完整文本和 token，重点题为原第 1、8 题。",'']
  for i,prompt in enumerate(prompts):
   context_only=research and i not in r['selection'].get('anomaly_analysis_indices',[i])
   out=dict(request=i+1,original_g22_question=r['selection']['selected_indices'][i]+1 if research else None,prompt=prompt,max_tokens=r['max_tokens'],first_different_token=c['first_diff'][i],anomaly=('批次上下文；不作为首两 token 文本异常案例' if context_only else c['category']),reason=('经负责人批准保留以维持原g22八请求调度；本题不满足首两token明确异常条件。' if context_only else '与正常输出相比出现不可解释的乱码/重复符号，且与已认可异常原件逐 token 一致。'))
   if research:
    out.update(focus=i in (0,7),anomaly='无文本异常' if c['first_diff'][i] is None else '正确前缀后面接重复 !',reason='保持原八请求批次；按两个 owner 的一致性及至少六题明确异常判定，历史逐题差异另列。')
   for phase in ('baseline','fault','fault_repeat','off','health'):
    x=choice(rows[phase]['outputs'][i],research);entry=dict(request_id=x.get('request_id'),text=x['text'],token_ids=x['token_ids'],prefill_token_id=x['token_ids'][0],decode1_token_id=x['token_ids'][1])
    if phase in ('baseline','fault'):
     entry['top5_each_generated_token']=x['top5'] if research else x['logprobs']['top5']
     assert len(entry['top5_each_generated_token'])==len(x['token_ids'])
     entry['top5_each_generated_token']=[{token:dict(value,server_incremental_text=value['text'],decoded_single_token=token_decoding[token]['decoded_single_token'],vocabulary_token=token_decoding[token]['vocabulary_token']) for token,value in step.items()} for step in entry['top5_each_generated_token']]
    out[phase]=entry
   complete_outputs.append(out)
   shown=copy.deepcopy(out)
   if research:
    for phase in ('baseline','fault'):
     values=shown[phase].pop('top5_each_generated_token')
     shown[phase]['top5_each_generated_token_reference']=dict(file=h+'-output-evidence.json',request=i+1,phase=phase,steps=len(values))
   text += block(shown)
  if research:(HERE/'artifacts'/(h+'-output-evidence.json')).write_text(json.dumps(safe(complete_outputs),ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
  text += ['非有限 logits 与 token 0 的关系（独立从完整保存值重算 argmax；不赋予 NaN 数学排序语义）：','']+block(c['effects']['sampling'])
  if research:
   text += [f"C3 第8题第一个不同 token 在第 {c['first_diff'][7]} 位；每一步非有限计数与实际 argmax 见上面的 sampling。ND 写入丢失使 gate/o_proj 读取未更新 base；这与 C2 主动写 +Inf 不同。",'',
            '本次 C3 的 msprobe 归约在只读 CPU 副本上计算；模型张量、alias 存储/owner 守卫未改。该观察器后端与 C1/C2 不同，逐阶段透明性仍须独立通过。','',
            '[h24 单题诊断](artifacts/h24-rejected-case.json)：单独运行第8题时写入丢失命中、logits 改变，但答案正确。[h25 B8 诊断](artifacts/h25-rejected-case.json)：7/8 题文本异常，第8题从历史的 `1!!!` 变成 `12!!!`，在 fault 后退出，**没有执行 fault_repeat**。本轮结论为“这个故障的推理异常依赖批次上下文”；分配历史、未初始化或残留 base 内容是候选解释，尚未证明为底层原因。','',
            '与 g22 的逐题对照（差异保留，不再要求逐字相同）：','']+block(r['historical_comparison'])
  elif c['label']=='C1':text+=['C1 是 RMS 均方低估的 gain=2 效果代理，不声称重演历史 kernel 或精确包含 epsilon 的比值。两步 logits 均有限，但完整 hidden/logits 和生成 token 已变化；不能用“没有 NaN”否定或证明故障。decode1 的输入 token 已与正常路径不同，因此层前差异还包含前一步采样变化的传播。','']
  else:text+=['C2 两步 logits 全 NaN；本次确定性采样返回 token 0，解码为 `!`。保存值上的 argmax 也为 0；这是该组合的观测结果，不是任意采样器的保证。','']
  text+=['### (c) 恢复','',f"off 和 health 与 baseline 的完整 hidden/logits 哈希逐位一致；所有采集步保存的完整张量也逐字节一致。生成 token/text 一致，资源和租约清零。详见 [review](artifacts/{h}-review.json) 与 tensor-effects 的 recovery。off/health 没有 msprobe 交付数据，不宣称状态区或临时区的整个统计窗口恢复一致。",'',
         '### (d) 观察器透明性','', 'baseline：同阶段开/关 msprobe 的完整 hidden/logits 逐位一致。fault：同阶段开/关 msprobe 的完整 hidden/logits 逐位一致。两项分别核对；fault 与 baseline 本身必须有差异。保存张量的逐字节对照见 tensor-effects 的 transparency。','']
 text+=['## C3 请求选择、原批次授权与单题失败','']+block(load(HERE/'g22-selection.json'))
 text+=['## 复现、原件和发布','', '配置、调度门禁、窗口记录见 [capture_plan_mix_20261201.md](capture_plan_mix_20261201.md)、[mix-isolation.json](mix-isolation.json)。CPU 结果见 [cpu-checks.json](cpu-checks.json)。产品文件逐字节保持不变，见 [mix-product-byte-comparison.json](mix-product-byte-comparison.json)。','',
 '```powershell','python experiments/qwen38_demo_cases_20261201/cpu_checks.py','python experiments/qwen38_demo_cases_20261201/run_demo_case.py --case under4 --attempt hNEW --capture-from h6 --mix','python experiments/qwen38_demo_cases_20261201/run_demo_case.py --case 39op --attempt hNEW --capture-from h10 --mix','python experiments/qwen38_demo_cases_20261201/run_demo_case.py --case alias --attempt hNEW --g22 --mix','```','',
 '`hNEW` 必须是未使用编号；还原 [raw-storage.json](raw-storage.json) 中的原件参考，将 [h6 review](artifacts/h6-reference-review.json) 和 [h10 review](artifacts/h10-reference-review.json) 放回对应 evidence/hN/review.json。固定 g22 runtime 按 [manifest](g22-runtime-manifest.json) 校验。每个容器最多 25 分钟；隔离只停止设备集合非空且完全属于 2/5 的外部容器，不删除容器或修改派发配置，窗口结束退出监控。','',
 '原始 report、源码 tar、完整张量及张量归档留在本地 ignored 目录和 124，不进入 Git。公开 ZIP 只有 baseline/fault 的 statistics、stack、construct、配置和源码 manifest。h21 多采的 off 也不交付。原 h1–h14/g 系列不改写。','',
 'L1 对照：[h9](artifacts/h9-L1-control-statistics.zip)、[h13](artifacts/h13-L1-control-statistics.zip)、[g22](artifacts/g22-L1-control-statistics.zip)，原/重打包 SHA 见 [l1-controls.json](l1-controls.json)。失败和被新范围替代的尝试见 [mix-attempts.json](mix-attempts.json)。','',
 '采集代码对应关系：[capture-runtime-comparison.json](capture-runtime-comparison.json)。公开文件校验：[SHA256SUMS](SHA256SUMS)。33 长上下文多页任务另行处理。','']
 (HERE/'QWEN38_THREE_FAULT_CASES.md').write_text('\n'.join(text),encoding='utf-8',newline='\n')
 (HERE/'mix-delivery.json').write_text(json.dumps(delivery,indent=2)+'\n',encoding='utf-8',newline='\n')
 raw_records=[];isolation=[]
 attempts=set(['h6','h9','h10','h13']+[x['attempt'] for x in cases]);attempts.update(p.name for p in (HERE/'evidence').glob('h*') if p.is_dir() and p.name[1:].isdigit() and int(p.name[1:])>=15)
 for h in sorted(attempts):
  folder=HERE/'evidence'/h
  for rel in ('evidence/report.json','source.tar.gz','source_manifest.json','tensor-evidence.tar.gz'):
   f=folder/rel
   if not f.exists():continue
   remote='/home/dcat-historical-three-20261130/'+h+'/'+('source/source_manifest.json' if rel=='source_manifest.json' else rel)
   if rel=='source.tar.gz' and int(h[1:])<15:remote=None
   raw_records.append(dict(attempt=h,local=str(f.resolve()),remote=remote,**digest(f)))
  if (folder/'isolation.jsonl').exists():isolation.append(dict(attempt=h,events=[json.loads(x) for x in (folder/'isolation.jsonl').read_text().splitlines()],exit=load(folder/'exit.json')))
 folder=HERE.parent/'historical_three_qwen38_20261130/evidence/g22'
 for rel in ('evidence/report.json','source-manifest.json'):
  f=folder/rel
  if f.exists():raw_records.append(dict(attempt='g22',local=str(f.resolve()),remote='/home/dcat-historical-three-20261130/g22/'+rel,**digest(f)))
 (HERE/'raw-storage.json').write_text(json.dumps(raw_records,indent=2)+'\n',encoding='utf-8',newline='\n')
 (HERE/'mix-isolation.json').write_text(json.dumps(isolation,indent=2)+'\n',encoding='utf-8',newline='\n')
if __name__=='__main__':main()
