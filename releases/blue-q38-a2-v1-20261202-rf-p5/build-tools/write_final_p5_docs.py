from pathlib import Path
from collections import Counter
import json,hashlib,re,datetime,sys
b=Path('experiments/q38_a2_full_20261201');d=Path('docs/worker_core_v1/q38_a2_full_20261201');reg=Path(sys.argv[1])
def load(p):return json.loads(Path(p).read_bytes())
def ref(p):return dict(path=p.as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def write(p,s):p.write_text(s,encoding='utf8',newline='\n')
status=load(reg/'49-variant-status.json');assert status['counts']==dict(FORMAL_PASS=48,E0=0,NOT_APPLICABLE=0,V1_CLOSED=1)
assert load(b/'RF-final-registration-review-r6.json')['status']=='RF_L3_VERIFIED'
by={r['mechanism']:r for r in status['items']};plan=load(d/'p4-regression-plan.json')
for item in plan['entries']:
 r=by[item['mechanism']];item['status']=r['status'];item['formal_qualification']=r['qualification_granted'];item['final_implementation_sha256']=status['implementation_sha256'];item['final_result']=r;item['consistency_status']='RF_FINAL_CHAIN_VERIFIED' if r['qualification_granted'] else 'V1_CLOSED_NOT_REGISTERED'
plan.update(state='P5_FINAL',release_implementation_sha256=status['implementation_sha256'],release_source_commit='1dcadf472e1dc7b8424eda7f8a16aa008c9b3a0d',release_tag='blue-q38-a2-v1-rf-p5-20261202',active_window=None,final_verification_current=dict(status='ALL_48_CHAINS_VERIFIED',actual_runs=42,representative_reuse=6,index=ref(b/'RF-48-final-bundle-index-r6.json')),final_status_counts=status['counts'],final_registration=ref(reg/'l3.json'))
write(d/'p4-regression-plan.json',json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
log=d/'v1-decision-log.md';text=log.read_text(encoding='utf8');number=max(map(int,re.findall(r'^## D(\d+)',text,re.M)))+1;decision='D'+str(number).zfill(3)
write(log,text+'\n## '+decision+' · '+datetime.datetime.now(datetime.timezone.utc).isoformat()+' · RF与正式登记闭环\n\n48份完整验收链通过最终RF复核：42次实际新进程运行，6项只在同RF、同类别、同部署SHA条件下复用代表项。L3 SHA `'+ref(reg/'l3.json')['sha256']+'`。49项状态为48 FORMAL_PASS、0 E0、0不适用、1 V1_CLOSED（alias15确定性不足，原件保留，未导出正式能力）。41行台账、实际目标census、离线效果、两份cfe均已生成。CPU677通过/2既有跳过、无设备安装、Native字节、已选择A/B/C实测、四类安装后dcat路径及负例已核对。P5只打包已验证R6字节，不重建产品、不改历史原件/标签；后续发行提交记录外层包SHA与推送验证。\n')
task=d/'v1-effective-task.md';s=task.read_text(encoding='utf8');a=s.index('## 7. 当前快照');z=s.index('## 8.',a)
snap='''## 7. 当前快照（FINAL，DECISION）

- 49项最终状态：48 FORMAL_PASS、0 E0、0不适用、1 V1_CLOSED。alias15因同组合指纹不可重复而关闭，不进入正式L3/cfe。
- 最终RF复用已安装验证的R6产品字节：源码1dcadf472e1dc7b8424eda7f8a16aa008c9b3a0d，实现2c4d0c83720e37a4cef7413f8558185289685c7eda871a12fe95edaa7ec36755。
- 42次实际新进程复核完成，6项按同类别＋精确部署身份复用代表项；完整验收原件和最终logits/hidden/hit指纹门禁均通过。
- CPU677通过、2既有研究入口跳过；无设备安装、Native、选定A/B/C与四类安装后dcat路径通过。未证明的失败边界按C兜底，不承诺全部49项可非致命恢复。
- 正式L3、41行台账、49项实际census、效果表和两份cfe已生成。P5发行标签blue-q38-a2-v1-rf-p5-20261202；具体制品与远端推送状态见P5交付索引及发行记录。
- 无活动NPU窗口；隔离撤销记录齐全。不沿用本次结果声明A3、V4或其他软件/模型/部署组合资格。

'''.replace('DECISION',decision)
write(task,s[:a]+snap+s[z:])
p=d/'v1-install-and-recovery.md';s=p.read_text(encoding='utf8');s=s.replace('状态：P5 交付说明准备稿。安装 wheel 的公共、外部、持久、B8 四类 dcat 路径已完成；最终 RF 链及登记表仍在生成，不能据此提前启用组合。','状态：P5 最终安装说明。48项完整验收与RF证据链已通过，alias15关闭；安装 wheel 的公共、外部、持久、B8 四类 dcat 路径已完成。');write(p,s)
table=[]
for profile in sorted({r['profile'] for r in status['items']}):
 c=Counter(r['status'] for r in status['items'] if r['profile']==profile);table.append('| '+profile+' | '+str(c.get('FORMAL_PASS',0))+' | '+str(c.get('V1_CLOSED',0))+' |')
summary='''# A2 + vLLM 0.26 v1：P5 一页交付摘要

最终状态：**48项正式通过，0项E0，0项不适用，1项v1关闭**。范围为49个机制/变体/profile，不是49行故障库；41行台账中，31行映射本次范围，另外10行不在本次v1验收内。库行15、27都映射到同一个关闭变体alias15，因此有29行取得本次正式映射资格，关闭变体仍只计1项。

| profile | FORMAL_PASS | V1_CLOSED |
|---|---:|---:|
TABLE

源码提交：`1dcadf472e1dc7b8424eda7f8a16aa008c9b3a0d`。原候选发行提交：`a7541815bd2a81572a0dec8d9faafabda8a27479`。最终发行标签：`blue-q38-a2-v1-rf-p5-20261202`；标签所指提交为P5发行提交，不更改原R6标签。实现SHA：`2c4d0c83720e37a4cef7413f8558185289685c7eda871a12fe95edaa7ec36755`。

安装包包含三个原样wheel（0.4.0rc7 / 0.3.0rc7）、680文件完整身份源码、候选源码包、三Native库及构建回执/sidecar、CPU与安装检查、环境身份、L3、41行台账、49项目标census、效果表、两份cfe、安装/恢复说明和决策日志。逐文件SHA见manifest.json、SHA256SUMS。两个大型原件ZIP只在D盘保存，Git交付索引记录路径与SHA；按verify_delivery.py说明合并至registration/originals即可完整离线重审。

验证：原验收均为两个owner、同组Worker三个循环A/B/B；最终42次实际新进程复核加6项同RF同类别/部署代表复用。logits、hidden及命中指纹精确比较，不用容差。CPU 677通过、2项既有研究入口理由跳过；每个实机窗口安装核对477个源码文件。区域恢复、资源清零、OFF/health、金丝雀和负例由完整原件证明。

dcat：RF wheel下公共、外部、持久及B8四类用户路径和重复操作负例已通过。实测是Python兼容入口和PRODUCT_ACCEPTANCE_ONLY真实许可路径，不声称黄区C++ ELF或免许可用户路径已实测；正式CFE由已核验L3生成，Worker可信准入仍须部署接入。

已知限制：

- 只覆盖Ascend910B4、CANN9.1、vLLM0.26、Qwen3.8 W8A8、TP2/eager及登记中的模型/软件/部署SHA；不得借用于A3、V4或其他profile。
- alias15原机制字节未变，但原base内容在不同循环/进程不可重复；保留真实命中和恢复证据，确定性组合关闭，未导出正式能力。
- 28为fresh-prefill query partition效果代理；41只在合法paged decode触发；视觉仅真实视觉编码prefill。无真实调用不制造调用。
- row24证明采样噪声与消费分数变化，模型logits/短文本未变；采样分数不是模型概率。4或16token截断回答不作准确率评级。非有限logits项的NLL/PPL等不可用指标保留null及原因，不设E1–E4。
- row2 B、row14 A/B和单rank失败恢复已实测，持久及普通宿主C隔离已实测；18/Native20模型A/B及未证明同步的通信异常保留原异常、按C处理，可能引擎退出。C拒绝新请求和enable，需重建服务。
- 耗时只记录，不作门禁或优化结论。changed小于applied合法，不豁免eligible失败。

关键决定：不重跑已收尾通过项；仅受影响项修复，最后做RF等价链；不放宽精确门禁；alias重复同因关闭继续收口；同类别复用仍要求精确部署SHA；原件不覆盖，P5只组装验证过的R6产品字节。
'''.replace('TABLE','\n'.join(table))
write(d/'P5-one-page-summary.md',summary)
print(json.dumps(dict(decision=decision,counts=status['counts'],l3=ref(reg/'l3.json'))),flush=True)
