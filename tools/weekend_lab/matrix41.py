"""Regenerate the row-based decision sheet without mutating any qualification."""
from collections import Counter
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT/'docs/v1.1-20261206/entry-audit-20261207'
O = P/'v4-blue-20261214'
W = ROOT/'docs/worker_core_v1'
SOURCES = {}


def load(path):
    data = path.read_bytes()
    SOURCES[path.relative_to(ROOT).as_posix()] = hashlib.sha256(data).hexdigest()
    return json.loads(data) if path.suffix == '.json' else data.decode()


HIST = {
    6:'22.wrong_row', 8:'8.restore_offset', 10:'Batch', 15:'15.alias_detach',
    17:'17.spatial_padding', 18:'18.api_half', 20:'20.buffer_substitute',
    22:'22.wrong_row', 23:'39.output_proxy', 25:'25.reduce_scatter',
    26:'26.fia_destination', 27:'15.alias_detach', 28:'28.fia.denominator_replay',
    30:'18.variance_under4 / 18.variance_over4', 33:'33.paged_decode',
    35:'28.fia.denominator_replay', 39:'39.matmul_range', 41:'41.tail_column'
}
# Preferred mechanism. Never sort on pass status.
CHOICE = {7:1, 30:1, 38:1}
EXCEPTIONS = {
    1:('配置类','rope_scaling 在装载时决定位置频率，须另起配置对照'),
    4:('配置类','离线校准集改变制品，运行中改 scale 不能还原校准流程'),
    5:('不适用','能力缺失属于架构选型，未约定可注入目标'),
    8:('暂缓','公共 8 已有 C2/C3 路径，须另证 CP 有效行与 padding、combine 归属及真实消费者'),
    13:('待开发','Qwen4 扩展已有路由量化试验，其他部署需证实分数到专家选择的关系'),
    25:('不适用','独立 HCCL 工具已决定不支持，不用第 38 行抵数'),
    27:('复用其他行','复用库 15 的 ND 别名链，需确认同一视图和消费点才计入'),
    29:('不适用','目标是 310P 硬件条件，本批为 A2 或 A3，软件近似不能证明硬件缺陷'),
    33:('暂缓','Source105 的真实 Worker 单点有效果和恢复，不能外推到当前镜像、形状和完整层集'),
    34:('待开发','历史 split-K 精度代理不能证明特定 shape 的 matmul 加法融合路径，需同形状融合开关对照'),
    35:('复用其他行','复用库 28 分母重放，需确认同一分母贡献和消费位置'),
    36:('配置类','BIOS 在服务外配置，不能用张量扰动代替'),
}
WHY = [
    '', '', '直接在持久权重上重量化，符号位损坏留作扩展', '在门控激活结果上截断有效精度',
    '', '', '选错 cos/sin 行更接近错误读取，clip 只覆盖边界位置',
    '在 MLP 汇合前移除行贡献，输入衰减不等于整行丢失', '', '在重量化边界触发饱和',
    '多请求共享 scale 才会发生跨样本挤压，单请求放大不等价', '直接干预激活重量化',
    '按词表分片改写指定 token 行，需区分量化致重叠和直接替换', '', '在旋转后的 K 写入位置逐 token 量化，避免混入旋转前饱和',
    '保留别名关系对照并检查真实写回丢失', '选卷积计算精度而非输入量化',
    '选择空间 padding 偏差，需区分普通与转置卷积', '以真实 API 运算为目标，输出缩放仅作对照',
    '改变 lm_head 累加精度并检查次序', '选输入缓冲区替换，视觉精度是另一边界',
    '改持久 scale 而非单次输出', '在位置编码读取时交换行',
    '输出非有限只复现可见后果', '在采样指数噪声源引入偏差', '',
    '选择 FIA 目的区，需追踪真实消费', '', '直接重复 softmax 分母贡献比缩放输出更贴近原故障',
    '', '先选低估方差并保留高估对照，分别检查方差与归一化输出',
    '直接破坏 scale 传递，路径切换另列', '优先卷积输入量化，计算精度只作扩展',
    '', '', '', '', '只改变重量化舍入方向，固定尺度',
    '原生集合通信边界最接近通信量化，入口变体独立验收',
    '选累加范围异常，输出非有限不证明内部溢出',
    '块内错槽能隔离错误写入，跨块另验映射', 'D032 已指定 41.tail_column，撤销旧 41→20，早期原文另待核'
]

def main():
    contract = load(P/'fault-contracts-41.json')
    old = load(W/'fault_library_coverage_20261124.json')['rows']
    public = load(W/'public_17_final_status.md')
    single = load(W/'attention33_arch22_s2_single.md')
    assert 'source105' in single.lower() and all(x in public for x in set(HIST.values()) if not x.startswith('18.variance'))
    rc = load(P.parent/'rc1-registration-state.json')
    receipts=load(O/"rc1-receipts.json")["internal"]
    reviews = {k:v for f in (P/'weekend-20261211').glob('q4-1212-product*review.json') for k,v in load(f)['rows'].items()}
    from receipts14 import summarize,incidents,coverage
    ledger=load(O/'capability-records.json')
    tests,failures=summarize(ledger)
    source12=load(O/'row12-source.json')
    for source in ('development-v4.json','development-v41.json','collector-audit.json','q38-survey-r1-bindings-v2.json'):
        load(O/source)
    assert '旧台账41→20作废' in load(W/'q38_a2_full_20261201/b1-r4-display-20261204/coverage-review.md')
    g = {x['internal_name'] for x in contract['generic_contracts']}
    catalogue = {r['public_name']:r['internal_names'] for r in rc['records']}
    lib = {x['internal_name']:r['row'] for r in contract['contracts'] for x in r['variants']}
    assert len(g)==20 and len(lib)==47 and not g.intersection(lib)
    assert g | set(lib) == {n for names in catalogue.values() for n in names}
    assert len(WHY)==42 and len(old)==len(contract['contracts'])==41
    assert set(EXCEPTIONS)==set(range(1,42))-set(lib.values())
    from review_more import ROUTES,INDEXER
    adapted={v:k for k,v in {**ROUTES,**INDEXER}.items()}
    lib.update(adapted)
    snapshots=[(p.name,load(p)) for p in sorted((O/'local-trials').glob('*.json'))]
    deployment_scopes,tests=coverage(ledger,load(O/'entry-regression/capability-records.json'),snapshots,lib)
    refs={(t['model'],k):'local-trials/'+origin for origin,t in snapshots for k in t['accepted']}
    models = dict(q38='Qwen3.8 rc1',q4='Qwen4',v4='V4',v41='V4.1')
    rows = []
    for i,(r,y) in enumerate(zip(contract['contracts'],old),1):
        assert r['row']==y['row']==i
        vs = {x['internal_name']:x for x in r['variants']}
        assert all(k in catalogue[z['public_name']] for k,z in vs.items())
        action,why = EXCEPTIONS.get(i,('独立配方', WHY[i]))
        preferred = list(vs)[CHOICE.get(i,0)] if vs else '—'
        representative = ('B.3 '+preferred) if vs else preferred
        if i in (6,8,18,27,28,33,35,41):
            representative = 'v11 '+HIST[i]
        if i==13:
            representative='Q4 扩展 q4.row13.router_quant_noise'
        if i==34:
            representative='研究 split-K（代理）'
        fault={12:source12['fault'],41:'KV 缓存尾列扰动（D032）'}.get(i,r['reference_fault'])
        record = dict(row=i, fault=fault,original_mapping=HIST[41] if i==41 else y['capability'],
                      historical_provider=HIST.get(i),disposition=action,proposed=representative,
                      reason=why,variants={k:z['public_name'] for k,z in vs.items()},models={})
        for s in models:
            current = []
            for k,z in vs.items():
                q = z['deployments']['original_026']
                real = s=='q38' and q['execution']=='实机复核通过'
                receipt = receipts.get(k) if s=='q38' else None
                formal = receipt and receipt.get('screenshot_row')==i
                stage = '正式入口' if formal else '真实权重' if real or receipt else '小样开发' if (s,k) in tests else '静态'
                current.append(dict(name=k,source='B.3',stage=stage,rc1=receipt,positions=tests.get((s,k)),
                    conformance=q['conformance'] if real else '未验证',
                    evidence=q['evidence'] if real else refs.get((s,k),'capability-records.json') if (s,k) in tests else None,failures=failures.get((s,k),[])))
            for k,idx in adapted.items():
                if idx==i and (s,k) in tests:
                    current.append(dict(name=k,source='DeepSeek 开发',stage='小样开发',positions=tests[s,k],
                        evidence=refs[s,k],conformance='未验证',failures=[]))
            if s=='q4' and i==13:
                z=reviews['q4.row13.router_quant_noise']
                assert z['audit']=='CLEAN'
                current.append(dict(name='q4.row13.router_quant_noise',source='Q4 扩展',
                    stage='真实权重',conformance='未验证',note='12 日真实路由读取，基线不稳定，逐位恢复未证实'))
            # A cell may have development evidence for an alternative only.
            hits = [v for v in current if v['stage']!='静态']
            rep = next((v for v in hits if representative==v['source']+' '+v['name']),None)
            conformance = rep['conformance'] if rep else '不适用' if action in ('配置类','不适用') else '未验证'
            stage = max((v['stage'] for v in hits),key=['静态','小样开发','真实权重','正式入口'].index,default='静态')
            if s.startswith('v'):assert conformance not in ('满足','限定范围满足','效果代理')
            assert conformance in contract['conformance_states']
            record['models'][s]=dict(stage=stage,conformance=conformance,variant_details=current,
                                      observed=[z['name'] for z in hits],representative_tested=bool(rep))
        rows.append(record)

    summary={}
    for s in models:
        seen=[r['row'] for r in rows if r['models'][s]['observed']]
        summary[s]=dict(rows_with_evidence=seen,conformance=Counter(r['models'][s]['conformance'] for r in rows),
            stage=Counter(r['models'][s]['stage'] for r in rows),
            variants=sum(len(r['models'][s]['observed']) for r in rows),
            rc1_generic_names=sorted(g.intersection(receipts)) if s=='q38' else [],generic_sites={k:tests.get((s,k)) for k in sorted(g)},library_sites=sum(tests.get((s,k),0) for k in lib))

    from coverage_scopes import decorate
    grid=decorate(rows,models,summary)
    assert all(x['conformance'] in contract['conformance_states'] for r in rows for x in r['models'].values())
    out=dict(deployment_scopes=deployment_scopes,incidents=incidents(ledger),archive_root='.codex-tmp/weekend-1212',proposals='CONFIRMED_38_28_18_DEFER_8_33_CONDITIONAL_6',qualification_granted=False,
             counting_policy=contract['counting_policy'],sources=SOURCES,rows=rows,summary=summary,
             specialist_only=sorted(k for k in reviews if not k.startswith('q4.row')))
    for origin,t in snapshots:
        for f in t['failures']:
            out['incidents'].append(dict(model=t['model'],sha256=t['manifest_sha256'],**dict({'name':t.get('name','b3.row23.nonfinite_projection')},**f)))
    for index,event in enumerate(out['incidents']):
        for r in rows:
            if event.get('name') in r['variants']:
                r['models'][event['model']]['historical_failures'].append(index)
    lines=['# 41 行证据矩阵 · 代表 38、28、18 已确认，6 须与 22 分证，8、33 暂缓','',
        '每格的阶段统计该变体已有的最高证据，执行状态另列。新普查中仅看见绑定时不判定触发。JSON six_stages 记录源码、实例、触发、注入、恢复和符合程度，new_survey 独立保留本次观测。incidents 列出失败阶段、原因与原件。详见 [74 项采集反查](collector-audit.md)。','',
        '历史 0.18 环境为 v11 方案口径，未逐项复核镜像摘要。静态格沿用左侧建议来源和名称。仅扩展项有证据时，建议项仍为未验证。所有计数按库行去重。','',
        'Qwen3.8 阶段使用 81f5cdd2 实际截图与 65 份日常验收记录（53 份经迁移核对，12 份来自 c22）。正式入口指蓝区 rc1 命令截图，非黄区 ELF。符合程度仅采纳原 0.26 合同中逐项实机复核的结论。截图库 35 复用库 28，按配方只在 28 计一次。Qwen4 路由有读取记录，基线不稳定。V4 系列使用 dummy 权重，蓝区模拟 dcat 通过仍按小样开发记录。当前没有新增正式资格。','',
        *grid]
    for r in rows:
        cells=[]
        for x in r['models'].values():
            names=[('B.3 ' if k in r['variants'] else '')+r['variants'].get(k,k) for k in x['observed']]
            flags=''.join('●' if value else '○' for value in x['progress'].values())
            cells.append(' · '.join([x['conformance'],x['stage']+' / '+x['representative_stage'],flags,x['execution']]+names+([x['condition']+' · '+x['basis']] if x['condition'] else [])+(['视觉分支 '+next(v['condition'] for v in x['variant_details'] if '.visual_' in v['name'])] if r['row']==20 else [])))
        old=r['v11_scope']
        cells.append('—' if not old else old['provider']+' · '+old['model']+' · 0.18 系列 · '+('TP1' if old['tp'] else 'TP 待核')+' · '+old['status'])
        lines.append('|'+ '|'.join([str(r['row']),r['fault'],r['proposed'] if r['proposed']!='—' else r['disposition']]+cells)+'|')
    lines+=['','## 代表选择与两条代码线对照','',
            'v11 列按历史库行映射。公共 8 仍欠 CP 归属证明。D032 指定 41.tail_column，旧 41→20 作废。第 12 行原文见 row12-source.json。第 33 行 Source105 只有首层、首个 decode 的单点记录。配置类在运行中注入范围标不适用。','',
            '|库行|处置|v11 对应或候选|B.3 内部实现（含扩展）|选择理由|','|---:|---|---|---|---|']
    for r in rows:
        lines.append('|{}|{}|{}|{}|{}|'.format(r['row'],r['disposition'],r['historical_provider'] or '—','、'.join(r['variants']) or '—',r['reason']))
    lines+=['','## 附表 · 变体、位置与通用原语','',
        '数字为逐位置回执数，空白表示这里没有引入该证据。rc1 的 20 个通用原语均有日常回执。QSA、GDN 六项状态实验单列于 JSON 的 specialist_only。','']
    for s,t in summary.items():
        lines.append(f"- {models[s]} 有证据的库行 {len(t['rows_with_evidence'])}，涉及 {t['variants']} 个库变体。阶段分布 {dict(t['stage'])}。")
    lines+=['','|内部实现|库行|V4|V4.1|','|---|---|---:|---:|']
    for k in [*lib,*sorted(g)]:
        lines.append(f"|{k}|{lib.get(k,'通用，不计行')}|{tests.get(('v4',k),'')}|{tests.get(('v41',k),'')}|")
    lines+=['','## 精确部署与模型开发覆盖','',
        '主表按模型取各有效配置已通过库行的并集，同一变体的位置数取单配置最大值。下表按精确身份分列，开发证据没有产品资格。','',
        '|模型|部署身份|证据|库行|','|---|---|---|---|']
    for dep in deployment_scopes.values():
        lines.append('|{}|{}|{}|{}|'.format(dep['model'],dep['identity'],dep['source'],'、'.join(map(str,dep['rows']))))
    lines+=['','## 后续顺序','',
        'V4 和 V4.1 第 23 行已完成小样新增适配，Qwen4 另做真实权重验收。P0 依次为 23、24、2、21、22、3、13，P1 为 6、39。第 6 与 22 须分证，DSpark 独立验证。第 38 行入口与 Native HCCL 必须分别验证。能在蓝区以公开源码或配置切换验证的继续开发，A3 专属、TP8 实机、真实权重和闭源路径留给黄区。','']
    (O/'matrix41.md').write_bytes('\n'.join(lines).encode())
    (O/'matrix41.json').write_bytes((json.dumps(out,indent=2,ensure_ascii=False)+'\n').encode())
    daily=O/'daily.md'
    marker='## 早期窗口记录（保留原始时间顺序）'
    body=daily.read_text('utf8').split(marker)[-1].strip().removeprefix('# 12 月 14 日开发进展').strip()
    daily.write_bytes(('\n'.join(['# 12 月 14 日开发进展','']+grid[:-4])+'\n\n'+marker+'\n\n'+body+'\n').encode())
    print({k:t['rows_with_evidence'] for k,t in summary.items()})


if __name__ == '__main__':
    main()
