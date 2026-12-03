"""Regenerate the morning snapshot from reviewed evidence and live state."""
import json
from collections import Counter
from datetime import datetime,timezone,timedelta
from pathlib import Path

base=Path('docs/worker_core_v1/q38_a2_full_20261201')
state=json.loads(Path('releases/yellow-handoff/p5-b1/overnight-state.json').read_bytes())
progress=json.loads((base/'night-range-progress-20261204.json').read_bytes())
summary=state['range_review'];tasks=state['tasks']
readonly=state.get('readonly_review',{})
qwen_note=(f"独立复核完成：{readonly['qwen']['directly_applicable']}项源码/目标检查通过，{readonly['qwen']['needs_adaptation']}项需适配；两个rank一致。仅只读证据，不授予资格"
           if 'qwen' in readonly else tasks.get('readonly_census',{}).get('status','PENDING'))
v2_note=(f"独立复核完成，Qwen静态技术模板对照：{readonly['v2']['technical_reference_counts']}；两个rank一致。静态匹配不代替V2模型路由；18/22另经实际站点审查进入开发单循环"
         if 'v2' in readonly else tasks.get('v2_readonly',{}).get('status','PENDING'))
v2_dev=state.get('development_reviews',{}).get('v2_single_cycles',{})
v2_dev_note=('18/22/39op三项已独立复核；每rank applied=220/108/332，failed=0，字节恢复、OFF/health及审计清零通过。18/22仅logprob变化，39op文本/token变化；各一owner一循环，不登记'
             if v2_dev else tasks.get('v2_development',{}).get('status','PENDING_LIVE_CENSUS'))
cases=[v for item in progress['items'] for v in item['scenarios'].values()]
counts=Counter(v['status'] for v in cases)
assert len(cases)==60 and summary['completed_observations']==progress['independently_reviewed_cases']
stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S +08:00')
lines=['# 夜间结果快照（继续执行中）','',f'生成于 {stamp}。计数由逐项原件复核生成；当前运行状态见 overnight-state.json。未完成项不记通过。','',
'| 项目 | 状态与证据 |','|---|---|',
'| P5-B.1 | 已推送；标签 blue-q38-a2-v1-p5-b1-20261203-r1；发行提交115731cc790085eed480838eef9117f517109a3d；ZIP SHA ad60f0ae93a563ac8e83294d10808dbd167a11dbb9caa63431508e65b0aec26c |',
'| 截图版本 | demo-freeze-20261203.json SHA bcf9a5be9be505991aa6598b1a5c41bfd092b76f41545e123c3c6eda6992b7f6；套件后12文件SHA核对通过。服务未启动，明早须负责人确认并再次验SHA |',
'| 黄区套件 | LATEST.json=READY已推送；ZIP SHA f10dfa70930dcc75e99fb83c4a4088e7f9c721bfdc4514d337fe48f0aa725e02；独立目录实跑host_setup→start_service→T0–T7→rollback通过，425原件独立复核；蓝区使用模拟dcat，不代表黄区ELF已验收 |',
'| overlay | P5-B与首次套件均用镜像overlay；差别为B.1新增运行库maps/stat身份准入。同镜像原字节只读挂回规范原路径后通过；产品/Native字节、算法与恢复协议未改。详见交接目录overlay-runtime-note.md |',
'| B.2候选 | CPU通过，未发布；TP4逐项不适用，不授予TP4资格。见p5-b2-tp-assumptions-49.md |',
'| 语义选点 | Qwen49目标CPU对照一致；不等于真实视觉技术模板已通过。模型适配候选未发布 |',
f"| 范围观察 | {summary['completed_observations']}/60场景已有独立复核：{summary['successful_execution_reviews']}项执行复核无问题，{summary['structured_refusals']}项配置范围拒绝（未注入），{summary['failed_observations']}项失败/刺激无效。另{counts['BLOCKED_TECHNICAL_IDENTITY_NOT_RUN']}项技术身份阻塞未测，{counts['PENDING_INDEPENDENT_REVIEW']}项待测/待独立复核。不改变资格 |",
f"| Qwen只读 | {qwen_note} |",
f"| V2只读 | {v2_note} |",
f"| V2开发单循环 | {v2_dev_note}；模型目录只读，结果仅开发证据，不借用Qwen资格 |",
'| 架构草案 | v11-architecture-draft-20261204.md；包含软件栈/模型适配、Native、TP分片、持久query分页和新鲜度；未发布实现 |','',
'| 范围profile | 已复核 | 技术阻塞未测 | 待测/待复核 |','|---|---:|---:|---:|']
for profile in ('text','b8','8k','vision','communication'):
    statuses=[v['status'] for item in progress['items'] if item['profile']==profile for v in item['scenarios'].values()]
    c=Counter(statuses);pending=c['PENDING_INDEPENDENT_REVIEW'];blocked=c['BLOCKED_TECHNICAL_IDENTITY_NOT_RUN']
    lines.append(f'| {profile} | {len(statuses)-pending-blocked}/{len(statuses)} | {blocked} | {pending} |')
effects=summary['interface_effects']
lines+=['',f"接口变化{effects['interface_change_observed']}项、无变化{effects['interface_change_not_observed']}项、未知/部分/未注入{effects['interface_effect_unknown_or_partial']}项。它只比较返回文本、token及top-5 logprob，不代表完整词表logits；changed小于applied不判失败。",'',
'关键发现：长分段prefill在多个普通站点触发请求映射守卫；row3标量CPU参考及量化/持久证据扫描出现耗时限制；row40非有限输出引起HTTP JSON异常，恢复未证。原件均保留，C状态不继续新流量。row14三场景恢复已独立复核，256-token快照约8MB且建议剩余请求数已为0，已及时clean。详见night-range-boundaries-20261204.md。',
'',
'视觉阻塞：技术模板取自文本实例缺视觉塔时的torch.nn.Conv3d类预期，实际是vLLM CustomOp；两rank九个名称在configure前拒绝。四个代表项12场景未测，不能用旧P5-B视觉结果替代B.1新技术模板检查。冻结包未改；详见night-vision-technical-block-20261204.md。',
'后续只读补证：两rank的实例分派指向本对象的AscendConv3dLayer.forward_oot；该源码走Conv3d，不受enable_linear=true影响。尚未执行视觉前向或修正模板；候选方案见night-vision-template-candidate-plan-20261204.md。',
'R16进一步证明两rank的绑定self和类函数对象身份，26份原件SHA回放通过；night-vision-function-identity-review-20261204.json只给元数据结论，不放行视觉项。V2的MoE/MLA角色及未观测的实际分支、组和行归属见night-v2-moe-mla-adaptation-plan-20261204.md。',
'R18已补V2初始化后的分支输入：两rank各26个MoE层序列并行关闭、存储gate无weight_fp32，TP成员[0,1]；全局_EP对象存在但EP配置关闭且MoE ep_group未配置。真实请求执行和combine行归属仍未证明。详见night-v2-moe-runtime-review-20261204.json；适配接口细稿见v11-adapter-contracts-draft-20261204.md。',
'',
'B8双请求确实同时进入，共享两次纯decode批次；每rank实际批调用applied608、changed577，按请求参与汇总为1216/1154，不重复算成物理调用。普通/持久文本双提交由宿主串行，不能声称模型级并发。详见night-b8-count-review-20261204.json。',
'',
'明早建议顺序：',
'1. 黄区可先按已READY的冻结套件做T0–T7；效果数值不要求与蓝区相同。视觉9项遇到当前技术身份拒绝时保留证据，不手工改SHA。',
'2. 负责人确认演示启动后，先对12个冻结文件重新验SHA，再启动既定演示；卡位仍按独立目录/窗口使用。当前未启动。',
'3. B.2是否发布由负责人决定；候选只解决非TP2启动级拒绝，不能当成TP4资格，也不包含视觉模板修正。',
'4. 后续适配优先解决视觉技术模板与明确分派检查，再按需求处理分段prefill行映射、持久分页/新鲜度、V2新路线。各自独立候选和验证，不能把夜间范围观察转为已登记资格。',
'5. 本夜已完成的单循环、只读补证和原件复核不重复跑；新实现才按受影响范围开新窗口。',
'',
f"当前窗口：{state.get('active_window') or '无；查看状态文件的下一阶段记录'}。自动队列r7在视觉身份拒绝后停止，后续按审查决定使用同一账本内的有界窗口继续。每窗启动检查/home至少15GiB，单窗不超过7000秒。",
'','负责人停止入口：','',chr(96)*3+'sh','sh /home/dcat-overnight-20261203/release-cards.sh',chr(96)*3,'',
'仅停止本夜账本中PID/容器label可核对的窗口、控制器及隔离监控，释放卡2/5，保留原件；已覆盖开发窗口。不会启动或修改冻结截图服务，不删除模型/镜像/证据。状态文件每个阶段和窗口开关持续更新。']
(base/'overnight-results-20261204.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps(dict(reviewed=summary['completed_observations'],blocked=counts['BLOCKED_TECHNICAL_IDENTITY_NOT_RUN'],pending=counts['PENDING_INDEPENDENT_REVIEW'])))
