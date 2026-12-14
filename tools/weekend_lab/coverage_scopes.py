"""Pinned historical qualifications and deployment-specific row counting."""
import json
from pathlib import Path

LEGACY_COMMIT='c282d74ac4afebe33179b5d3dc04c53885b559c6'
LEGACY={
 6:('22.wrong_row','Qwen3-0.6B','C2 28/28，C3 56/56'),
 8:('8.restore_offset','DeepSeek-V2-Lite W8A8','C2 26/26，C3 52/52，MoE 路径'),
 10:('quant.batch_shared_scale','DeepSeek 投影','C2/C3 未授予'),
 17:('17.spatial_padding','Qwen3-VL-2B','C2 1/1，C3 2/2，Torch 单投影'),
 18:('18.api_half','Qwen3-0.6B','C2 113/113，C3 226/226'),
 20:('20.buffer_substitute','DeepSeek-V2-Lite W8A8','C2 135/135，C3 270/270，输入替换'),
 22:('22.wrong_row','Qwen3-0.6B','C2 28/28，C3 56/56'),
 23:('39.output_proxy','Qwen3-0.6B','C2 28/28，C3 失败'),
 26:('26.fia_destination','SmolLM2-135M','C2 29/29，C3 58/58'),
 33:('33.paged_decode','Qwen3-0.6B FP16','Source105 单点，C2/C3 未授予'),
 39:('39.matmul_range','Qwen3-0.6B','C2 113/113，C3 226/226'),
 41:('41.tail_column','Qwen3-0.6B','C2 28/28，C3 56/56，D032'),
}

def legacy(row):
    if row not in LEGACY:return None
    item,model,status=LEGACY[row]
    return dict(provider=item,model=model,status=status,tp=1 if row!=10 else None,
                image='vLLM-Ascend 0.18 系列（历史方案，未逐窗复核镜像摘要）',
                commit=LEGACY_COMMIT,path='experiments/c2c3_closure_20261117/C2_C3_MATRIX.md',
                transferable=False)

# Independent runtime injection recipes are a fixed subset of the 41 original issues.
OUTSIDE={1:'启动参数对照',4:'离线校准制品对照',5:'架构选型',25:'独立 HCCL 工具',27:'复用 15',35:'复用 28',36:'BIOS 配置'}
ART,HW,DEP,REQ,TOOL=('制品不具备','硬件分支不启用','部署配置未启用','测试请求未触发','工具未适配')
VIS=(16,17,32)
PLATFORMS=('A2','A3','A5')

def condition(i,s,platform,visual=False):
    if i==29:return (HW,'库 29 依赖 310P，当前平台 '+platform)
    if s=='q38' and i==13:return (ART,'text_config.intermediate_size=17408，64 层 dense，双 rank 专家与路由计数为零')
    if i in VIS or visual:
        return { 'v4':(ART,'0731 config.json 无 vision_config'),
          'v41':(DEP,'vision_config.num_hidden_layers=32，蓝区 --language-model-only，vl_model.py:75'),
          'q38':(REQ,'rc1 已有记录，本次 survey-r1 没有图片'),
          'q4':(DEP,'vision_config 存在，--language-model-only 且 image=0')}[s]
    if s=='q4' and i==10:return DEP,'max_num_seqs=1，新普查需单开多序列配置'
    if s in ('q38','q4') and i==34:return DEP,'--enforce-eager，缺融合对照'
    if s in ('q38','q4') and i==24:return REQ,'文本回归未覆盖随机采样'
    if i==8:return DEP,'第 8 行需要 CP，蓝区未启用上下文并行'
    if s in ('v4','v41'):
        if i==10:return DEP,'max_num_seqs=1，真实批共享未启用，单序列替代变体另计'
        if i==24:return REQ,'temperature=0，缺随机采样请求'
        if i==34:return DEP,'--enforce-eager，缺同 shape 图融合开关对照'
        if i==40:return REQ,'短请求缺跨块与压缩读写证明，需记录 slot_mapping 与真实页边界'
        if i==13:return TOOL,('num_hash_layers=3，四层仅层 3 候选' if s=='v4' else '读取实际哈希边界')+'，需关联父模块打分与专家选择'
    return None,None

def decorate(rows,models,summary):
    from collections import Counter
    refs={k:json.loads((Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214'/('development-'+k+'.json')).read_bytes()) for k in ('v4','v41')}
    base=Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214'
    audit=json.loads((base/'collector-audit.json').read_bytes())
    q4=json.loads((base/'q4-survey-r4-bindings-v3.json').read_bytes())['regression']
    for r in rows:
        i=r['row']
        r['v11_scope']=legacy(i)
        for s,x in r['models'].items():
            typ,why=condition(i,s,'A2')
            x['per_platform']={}
            for platform in PLATFORMS:
                kind,reason=condition(i,s,platform)
                omit=kind in (ART,HW)
                x['per_platform'][platform]=dict(in_scope=not omit,independent=not omit and i not in OUTSIDE,
                       exclusion=kind if omit else None,basis=reason if omit else None)
                if s=='v41' and i in (14,40,41):
                    x['per_platform'][platform]['packed_kv']=dict(in_scope=platform=='A5',
                      exclusion=None if platform=='A5' else HW,basis='dsa_v41.py:837 + device/device_op.py:52,1068')
            cell=x['per_platform']['A2']
            x.update(denominator=cell['independent'],exclusion=cell['exclusion'],other_scope=OUTSIDE.get(i))
            if i in OUTSIDE:x['conformance']='未验证'
            if cell['exclusion']:x['conformance']='不适用'
            for v in x['variant_details']:
                if i in VIS or i==20 and '.visual_' in v['name']:
                    k,detail=condition(i,s,'A2',True)
                    v.update(condition=k,note=detail)
                    if k==ART:v['conformance']='不适用'
            if i==13 and s=='q38':x['variant_details']=[]
            actual=x['observed']
            rep_obj=next((v for v in x['variant_details'] if r['proposed']==v['source']+' '+v['name']),None)
            x['representative_stage']=rep_obj['stage'] if rep_obj else '静态'
            if not x['denominator']:x['representative_stage']=OUTSIDE.get(i,'不适用')
            job=next((z for z in refs.get(s,{}).get('jobs',[]) if z['row']==i),None)
            failed=any(z.get('failures') for z in x['variant_details'])
            if s=='q38' and i==10:typ,why=REQ,'单请求没有共享 scale 的多请求证据'
            if s=='q38' and i==40:typ,why=REQ,'28 个输入 token 未证实跨块'
            if s=='q38' and i==6:typ,why=REQ,'未越过 4096 位置阈值'
            if s in ('v4','v41') and i==6:typ,why=DEP,'当前上下文 2048，不能验证 4096 阈值，错行另验'
            if s=='q4' and i==13:typ,why=None,None
            if s.startswith('v') and i in (2,21,24) and actual:
                typ,why=None,('单请求随机采样，噪声由 aten::div_ 消费' if i==24 else '真实量化投影读取，逐字节恢复，效果另列')
            if any(n.startswith('ds.') for n in actual):typ,why=None,'仅当前实测适配位置，未迁移代表变体资格'
            if s.startswith('v') and i==23 and actual:why='仅末层共享专家输出投影，非整个 MoE，未授予产品资格'
            x['execution']=('已观测，基线波动' if s=='q4' and x['denominator'] and not actual else '试注入失败' if failed and not actual else
                 '试注入成功' if actual else '已检查' if job or cell['exclusion'] else '未开始')
            x['reason_status']=why or ('原因待核' if not actual and x['denominator'] else None)
            x['current_survey']='r4 已拆除观测，基线 logprob 波动' if s=='q4' else '已检查'
            x.update(condition=typ,basis=why,history_reference=r['v11_scope'])
            bound=s=='q4' and any(all(w['supported'] for w in audit[z['name']]['q4_original'])
                              for z in x['variant_details'] if z['source']=='B.3')
            located=bool(actual or bound or (job and job['source'] and cell['in_scope']))
            x['progress']=dict(located=located,implemented=bool(actual or bound),trial=bool(actual),
                product_entry=bound or any(v.get('rc1') for v in x['variant_details']))
            for v in x['variant_details']:
                if v['source']=='DeepSeek 开发':
                    v['stages']=dict(source=True,instance=True,path=True,injected=True,recovery='恢复有回执',conformance='未验证')
                    continue
                a=audit[v['name']]
                done=v['name'] in actual
                if s=='q38':
                    v['new_survey']=dict(binding=a['binding'],trigger=a['trigger'],required=a['required'],
                                         evidence='q38-survey-r1-bindings-v2.json')
                if s=='q4':
                    v['new_survey']=dict(binding=q4[v['name']]['state'],trigger='待实测',
                         required=a['required'],evidence='q4-survey-r4-bindings-v3.json')
                v['stages']=dict(source=bool(done or job and job['source'] or bound),
                    instance=bool(done or v.get('new_survey',{}).get('binding')=='BINDING_OBSERVED'),
                    path=done,injected=done,
                    recovery=('状态重置，逐位未证实' if s=='q4' and done else
                              '恢复有回执' if done and (v.get('positions') or (v.get('rc1') or {}).get('daily_recovered')) else '待核'),
                    conformance=v['conformance'])
            x['six_stages']=dict(source=located,instance=any(z['stages']['instance'] for z in x['variant_details']),
                path=bool(actual),injected=bool(actual),
                recovery=sorted({z['stages']['recovery'] for z in x['variant_details'] if z['name'] in actual}) or ['待核'],
                conformance=x['conformance'])
            x['historical_failures']=[]
            x['scope_note']='实测和产品入口分别核对，历史资格不转移'
            if bound:x['scope_note']='12 日 Q4 原产品 supported 清单，14 日实测绑定见 new_survey'
            if actual and s in ('v4','v41'):x['scope_note']='已通过蓝区开发入口，未证明产品入口'
            if s=='q4' and i==13:x['scope_note']='产品专项开发开关，仅工程恢复，未登记'
    for s,z in summary.items():
        z['platforms']={}
        for p in PLATFORMS:
            z['platforms'][p]={field:[r['row'] for r in rows if r['models'][s]['per_platform'][p][field]]
                                for field in ('in_scope','independent')}
        cells=[r for r in rows if r['models'][s]['denominator']]
        any_rows=[r['row'] for r in cells if r['models'][s]['observed']]
        rep=[r['row'] for r in cells if r['models'][s]['representative_tested']]
        assert set(rep)<=set(any_rows)
        z.update(denominator=len(cells),applicable=[r['row'] for r in cells],any_variant=any_rows,
                 representative=rep,missing=[r['row'] for r in cells if r['row'] not in any_rows])
        z['conformance']=Counter(r['models'][s]['conformance'] for r in rows)
    lines=['## 按模型与平台统计','',
           '|模型 · A2 证据|任一变体|建议代表|尚无实测的独立库行|','|---|---:|---:|---|']
    for s,name in models.items():
        z=summary[s]
        lines.append(f"|{name}|{len(z['any_variant'])}/{z['denominator']}|{len(z['representative'])}/{z['denominator']}|"+
                     '、'.join(map(str,z['missing']))+'|')
    lines+=['','独立运行时配方沿用原清单。配置、选型、独立工具及复用的 1、4、5、25、27、35、36 单列。下表另从 41 行逐行计算，只排除制品不具备和硬件分支不启用。A3、A5 仅列静态范围，不迁移 A2 成绩。','','|模型|全库 A2 任一 / 代表|A3 范围|A5 范围|','|---|---|---|---|']
    for s,name in models.items():
        z=summary[s]
        a,b,c=[len(z['platforms'][k]['in_scope']) for k in PLATFORMS]
        lines.append(f"|{name}|{len(z['any_variant'])}/{a} · {len(z['representative'])}/{a}|{b}|{c}|")
    lines+=['','29 仅限 310P。Qwen3.8 无第 13 行路由。V4 0731 无视觉配置，排除 16、17、32。第 20 行保留非视觉变体。V4.1 的 FP4 packed KV 在 A2/A3 关闭，在 A5 保留，普通 KV 仍计入。详见 [启用条件](activation.md)。','',
            '下表顺序为建议代表符合程度、任一 / 代表证据阶段、定位 / 实现 / 试注入 / 产品入口、实际变体及本轮限制。● 已有证据，○ 未证实。定位含源码候选。历史列按原部署计，完整范围同步写进 JSON 各格的 history_reference。','',
            '|库行|故障|建议来源及变体|Qwen3.8 rc1|Qwen4|V4|V4.1|v11 既有部署与资格|','|---:|---|---|---|---|---|---|---|']
    return lines
