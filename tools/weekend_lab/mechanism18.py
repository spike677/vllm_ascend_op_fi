"""Row-level causal review. A changed answer and the target TP size are not evidence of a mechanism."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
P = ROOT/'docs/v1.1-20261206/entry-audit-20261207'
O = P/'v4-blue-20261214'
DATA = O/'review18'
C = P/'fault-contracts-41.json'
L = ROOT/'docs/worker_core_v1/q38_a2_full_20261201/v1-ledger-scope-D032.json'
LABELS = dict(M='原机理一致', P='部分机理一致', E='效果代理', U='证据不足')
# Each decision is tied to a specific implementation and capture, independently for each model.
# Columns: row, judgement, changed object, point, numeric consumer, difference from original.
Q4 = """2|M|第 3 层 QKV INT8 权重饱和加 96|首次读取前写入，跨步保持|npu_quant_matmul 权重实参|符合参数扰动分支，未声称复刻历史量化器
3|M|共享专家 gate 半区 BF16 尾数截至 0 位|SwiGLU 激活与乘法前，up 半区不动|AscendSiluAndMul.forward|门控输入分歧已证实，仅共享专家
6|P|4096 起回绕读取 cos/sin 行|旋转前，4095 保持，4096/4097 读 0/1|rotary_emb 及实际 Q/K 旋转输出|证明边界错读，未触发缓存容量不足，亦非钳到 4095
7|P|第 3 层已合并 MLP 的 prefill 输出清零|进入第 4 层残差前|attn_hyper_connection.combine_and_mix|丢失 MLP 贡献，未在 dispatch 处丢弃单专家的超容量行
9|M|缩小激活量化尺度，重编码并钳位 INT8|动态量化后，QMM 前|同一 qkv_proj 的 npu_quant_matmul|饱和由干预尺度触发，未证明原校准集导致的离群分布
10|P|同一调度批的激活共用 absmax/7 尺度，有效整数范围 [-7,7]|按真实子批在量化与 QMM 间更换码值和尺度|qkv_proj 的 QMM 读取成对操作数|证实 B8 共享和分辨率损失的组合，未分离共享与有效位宽缩小，未单独证明离群来源
11|M|激活码值在原尺度下放大重编码并钳位|动态量化结果交付前|配对的 npu_quant_matmul|对齐错误重量化的整数分支
12|P|首个基线 token 对应的 lm_head 本地权重行清零|词表投影前，仅归属 rank 改写|本地词表投影及 logits|补录原文要求错误量化造成映射重叠，单行清零未证明跨词碰撞
13|M|非哈希 MoE 的实际路由分数降精度|专家选择前，跟踪选择 ID、权重与输出|AscendFusedMoEMethod.apply|同输入对照证实专家 ID 和 MoE 输出变化
14|M|旋转后最后一个 K 按 token 对称量化回读|写目标页前，保留实际槽映射|GBSA 经 topk_indices 读取目标 K|证明旋转后 K 精度丢失，仅所选稀疏注意力槽
15|M|GDN 卷积状态写入私有副本，原槽未更新|首次 decode 更新时|下一步 causal_conv1d_update 读原槽|共享状态读写断开，未证明芯片私有格式触发
16|P|Conv3d 输入、权重、偏置转 FP16 并截短尾数|视觉 patch 卷积前|AscendConv3dLayer.forward_oot 及下游加法|证明操作数降精度，硬件乘加累积位宽未知
17|P|Conv3d 左、上各补 15 个零，时间轴不变|实际空间卷积前|patch_embed.proj 及后续加法|空间 padding 偏差成立，历史转置卷积 padding_h 加一和输出高减二未复现
18|P|q_norm 返回值乘 256|归一化返回后|rotary_emb|API 缩放已证，范围与 api_half 单元素和 FP16 转换不同
19|P|词表矩乘分 32 段逆序累加并截短每段和部分和尾数|局部词表结果汇聚前|tp.all_gather|顺序和精度同时改变，缺固定精度的正序对照
20|M|QMM 输入末行替换为前一行|真实 QMM 读取前替换，读后原址恢复|npu_quant_matmul|验证输入缓冲替代，不推断硬件指针错误
21|M|破坏 QKV 权重尺度及 FP32 派生副本|首次投影前保持，关闭时恢复|实际 npu_quant_matmul 尺度参数|覆盖实测投影和它已发现的派生表示
22|M|第二个位置起读取前一行 cos/sin|短序列旋转前|rotary_emb 的实际旋转|独立位置偏移实验，未复用第 6 行的回绕结果
23|E|词表投影已算出的列写入 Inf|局部输出汇聚前|汇聚后的对应 logits 列|未发生可证的 baddbmm 乘加中间溢出
26|P|GBSA 显式 out 重定向至残差副本，再镜像投影结果|第 3 层解码 GBSA 写入至残差合并之间|mlp_hyper_connection.combine_and_mix|实测错误目的区及合并读取，历史 FIA 内部越界未知
28|P|首个因果行分子固定，重复一次有效键的分母贡献|重算归一化结果后替换，门控前|注意力门控读取重放结果|局部公式相符，未改变融合内核的原始归约状态
30|M|用 64 倍二阶矩、原 epsilon 和权重重算 RMSNorm|重新取倒数平方根前改分母，返回旋转前写回|rotary_emb|符合归一化分母偏差，仅浮点前向，未复刻训练 INT 溢出
31|M|逐 token scale 除以 256，保留量化整数|动态量化交付 QMM 时|npu_quant_matmul 的 pertoken_scale|验证尺度传递错误
32|P|仅视觉输入按 E4M3 路径舍入|patch 卷积读取前|真实 Conv3d 与后继加法|输入精度分支有证据，未证实完整 FP8 计算或累加路径
37|M|固定输入与原 scale，对最近舍入匹配项改用 floor|局部量化后交给 QMM 前|同一激活、尺度的 QMM|D032 允许 floor。负数 floor 向负无穷取整，不能当作向零 trunc，未匹配项保持
38|M|BF16 私有发送缓冲按 absMax/127 往返 INT8|Native HcclAllReduce 传入前|真实 HcclAllReduce 读取反量化缓冲|符合 quantBits=8 发送端算法，未主张链路传输 INT8
39|E|词表投影 K 维从 2048 截成 32|局部结果聚合前|tp.all_gather|少算乘积，未证明累加器范围受限
40|P|同请求同块末两槽交换|预填充 KV 写入时|GBSA 的有效槽读取|实际错槽成立，样本在当前预填充内回读，未单独证明后续 decode 持续污染
41|U|V 末列置零|实际 KV 更新与 GBSA 读取之间|GBSA|输入替换、K 末列和 V 末列三个定义冲突，保留实测事实"""
V41 = """2|M|indexer.wq_b 的实际 INT8 参数重新量化|投影读前修改，清理时回填校验|npu_quant_matmul 权重输入|实测选中投影的参数扰动，不外推专家权重
3|P|独立 BF16 共享专家 SwiGLU 输出截尾数|门控乘法之后，down_proj 之前|down_proj.forward|时点从乘前移到乘后。量化对照未形成可证改写，严禁外推 W8A8
6|P|cos/sin 在 4096、4097 回绕至 0、1|4098 个提示 token 的旋转读前，4095 不动|旋转、真实 SWA 散写和稀疏 MLA|证明越界位置错读，未造成缓存容量不足或钳至 4095
7|P|第 0 层 MLP 输出清零|合并后的输出进入超连接前|npu_hc_post|整块贡献丢失，缺单专家部分有效行容量证据
9|M|激活 scale 除以 256 并按 INT8 饱和重编码|动态量化与矩乘之间|indexer.wq_b 的配对 QMM|饱和算术成立，不复现离群值来源
10|E|单请求的逐 token scale 放大 64 倍|实际 QMM 读前|indexer.wq_b 的 QMM|整数不变，属于第 31 行同类尺度传递错误。单请求也可发生挤压，但需要按新尺度重新量化并证明分辨率损失
11|M|原 scale 下放大激活值重新编码并钳位|动态量化后交付 QMM 时|indexer.wq_b 的 QMM|激活错误重量化成立
12|P|归属 rank 的 lm_head 词表行 10 至 12 置零|读取词表前，清理后原字节校验|aten::linear|多行碰撞由直接清零造成，未证明错误量化为根因
13|M|非哈希层 router_logits 量化|专家选择前，关联生产者、选择器与 dispatch|_select_experts → quant_method.apply|独立只观测对照和注入的 ID 不同，覆盖非哈希专家
14|P|SWA 联合 KV 旋转尾部 64 维按行量化|真实页写入后，以私有页替换一次 MLA 读取|npu_sparse_flash_mla|数值机理一致，私有联合页缺持久 K 写入和跨步证据
15|M|联合 KV 旋转原地更新改写私有副本|旋转后原别名仍是旧值|实际 scatter 写入后由稀疏 MLA 消费|原槽丢失更新，未声称复现私有格式触发
18|P|输入 RMSNorm 返回值乘 256|API 返回后，注意力前|vllm::dsa_v41_forward|实际缩放，范围与单元素 api_half 及 FP16 强转不同
19|P|词表乘积分 32 段逆序加，部分和与中间和截尾数|BF16 局部投影归约至汇聚前|vllm::all_gather|累加次序及精度一起改变，不能归因于单一因素
20|M|索引投影 QMM 的最后一行换成前一行|量化输入传给矩乘前|npu_quant_matmul|真实读入错误操作数，未断言硬件错址
21|M|indexer.wq_b.weight_scale 和派生表示|QMM 读取前修改，清理时逐字节核验|npu_quant_matmul|本次读取链存在实写与真实消费
22|M|第 63 位置单独读 62 的旋转行|64 token 旋转读前|旋转、SWA 散写和 MLA|短序列位置偏移，独立于第 6 行长上下文边界
23|E|共享专家 down_proj 已算出的结果写入 Inf|投影返回后合并前|aten::_foreach_add|未在 baddbmm 内部触发溢出
24|M|指数噪声的奇数列乘 65536|真实指数采样后，概率除法前|aten::div_|固定 seed 的非贪心请求，验证采样噪声消费
26|P|注意力输出重定向到私有残差|投影后至超连接消费前|npu_hc_post|有残差目的区写入证据，未定位历史 FIA 内部错误
28|P|首个因果键保留分子和真实 sink，分母重复一次键贡献|注意力归一化结果交付前|后续逆旋转|局部公式相符，未改融合内核归约状态
30|E|RMSNorm 返回值乘 8|归一化已经结束|vllm::dsa_v41_forward|忽略 epsilon 时对应二阶矩缩至 1/64，保留固定增益代理，未重算含 epsilon 的分母
31|M|交付的逐 token scale 除以 256|动态量化后，QMM 前|indexer.wq_b 的 npu_quant_matmul|成对读取的尺度传递错误
37|M|原尺度和输入保持，最近舍入匹配值改用 floor|实际 QMM 消费前|indexer.wq_b 的 QMM|符合 D032 明列的 floor，不等同负数向零截断
38|P|TP all_reduce 入口对称三值量化|Python TP 缓冲交给实际 collective 前|c10d::allreduce_|INT2 入口，不等同 Native HCCL 的 absMax/127 INT8
40|P|同请求私有 SWA 页交换 62 和 63 槽|原页写后，替代一次 MLA 读取|npu_sparse_flash_mla|仅私有页，未证明真实写错槽且持续到后续 decode
41|U|私有 SWA 页联合 KV 最后一列清零|实际页写入后至 MLA 读前|npu_sparse_flash_mla|联合尾列与历史 K 末列、输入替换的关系未决"""

Q = {'qfollow-r3':[2,3,6,9,14,15,18,20,22,30,31,40,41],'qfollow-r2':[11,12,13,19,21,39],
     'qplus-r1':[7,26],'qbatch-r2':[10],'qvision-r1':[16,17,32],'qspec-r1':[23,28],'qround-r1':[37],'qhccl-r1':[38]}
V = {'dsfield-r1':[2,7,9,10,11,12,13,14,18,19,20,21,23,24,30,31,37,38,40,41],
     'routing-r3':[3],'dsrope-r2':[6,15],'dsrow-r1':[22],'dsdest-r1':[26],'dsmass-r3':[28]}

def require(value,reason):
    if not value:
        raise ValueError(reason)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_bytes())

def encode(d):
    return (json.dumps(d,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode()

def ref(m,run):
    name=f'dcat-blue-1214-{m}-{run}'
    return 'local-trials/'+name+'.json' if run.startswith('routing') else name+'-review.json'

def mapping(m):
    runs = Q if m=='q4' else V
    table = Q4 if m=='q4' else V41
    out={}
    for line in table.splitlines():
        i,k,obj,when,who,delta=line.split('|')
        i=int(i)
        run, = [f for f,rows in runs.items() if i in rows]
        require(i not in out and k in LABELS and all((obj,when,who,delta)),str(i))
        out[i]=(run,LABELS[k],obj,when,who,delta)
    require(set(out)=={i for ids in runs.values() for i in ids},'review coverage')
    return out

def evidence_files():
    return sorted({ref(m,r) for m,runs in [('q4',Q),('v41',V)] for r in runs}|{ref('v41','routing-r2')})

def pin():
    return {p.relative_to(ROOT).as_posix():digest(p) for p in [C,L,*(O/k for k in evidence_files())]}

def verify_pins():
    expected=load(DATA/'review-pins.json')
    actual=pin()
    require(actual==expected,'Evidence changed, review required: '+str([k for k in actual if expected.get(k)!=actual[k]]))

def manifest_hash(d):
    return d.get('manifest_sha256') or d['manifest']

def ranks(m,i,run,d):
    if m=='q4':
        if run=='qspec-r1':return d['observations'][str(i)]['inject']['end']
        if run=='qplus-r1':return d['rows'][str(i)]['inject']['ranks']
        return d['rows'][str(i)].get('evidence',d)['inject']
    if run=='dsfield-r1':return d['rows'][str(i)]['counts']
    if run.startswith('routing'):
        proof,=[v for k,v in d['proofs'].items() if k.startswith('ds.row'+str(i)+'.')]
        return proof['inject']
    return d['observations'][str(i)]['live']

def adjudicate(m,i,d,ws):
    require(d['qualification_granted'] is False and len(ws)==2,'capture or rank count')
    require([w.get('rank',k) for k,w in enumerate(ws)]==[0,1],'rank IDs')
    for n,w in enumerate(ws):
        require(w.get('mode',i)==i and w['site'] and w['restored'] is True and not w.get('failed'),(m,i,'identity/recovery'))
        if i==12 and n==1:
            require(w.get('non_owner') is True and w['changed']==w['writes']==w['reads']==0,'vocab owner')
            continue
        require(all(w[k]>0 for k in ('writes','reads','changed')),(m,i,'real consumer'))
        if i==10 and m=='q4':
            merged=[s for s in w['steps'] if len(s['per_request'])==8]
            require(merged and all(len({p['id'] for p in s['per_request']})==8 and s['scale_used']!=s['scale_before']
                    and s['q_before']!=s['q_used'] and any(p['delta']>0 for p in s['per_request']) for s in merged),'B8')
        if i==13 and m=='q4':
            zero=d['rows']['13']['evidence']['observe'][n]
            require(not zero['writes'] and any(a['input']==b['input'] and a['ids']!=b['ids'] and a['output']!=b['output']
                    for a,b in zip(zero['steps'],w['steps'])),'router control')
        if i==13 and m=='v41':
            proof=load(O/ref(m,'routing-r2'))['proofs']['ds.row13.router_quant_noise']
            zero=proof['observe'][n]
            require(not zero['writes'] and not w['hash_routing'] and
                    zero['producer']==w['producer']==w['selected_input'] and zero['ids']!=w['ids']
                    and proof['inject'][n]['ids']==w['ids'] and w['consumers'],'routing pair')
        if i==37:
            if m=='q4':
                require(w['steps'] and all(s['scale_original']==s['scale_passed'] and s['same_storage']
                    for s in w['steps']) and sum(s['lowered'] for s in w['steps'])>0,'q scale')
            else:
                require(w['scale_before']==w['scale_after'] and w['used']==w['expected'] and w['lowered']==w['changed'],'ds scale')
        if i==38 and m=='q4':
            require('HcclAllReduce' in w['site'] and w['steps'] and all(s['caller_preserved'] and s['log_sha256']
                    and s['scale']==s['expected_scale'] and s['quantized']==s['reference'] for s in w['steps']),'send buffer')
    if i==10 and m=='q4':
        require([s['frame'] for s in ws[0]['steps']]==[s['frame'] for s in ws[1]['steps']],'batch alignment')

def archive_check(base):
    """Reconcile the pinned reviews with every original byte and the actual two-rank close/idle RPCs."""
    verify_pins()
    facts={}
    for m in ['q4','v41']:
        entries=[(i,t[0]) for i,t in mapping(m).items()]
        if m=='v41':entries.append((13,'routing-r2'))
        for i,run in entries:
            name=ref(m,run)
            doc=load(O/name)
            p=base/f'dcat-blue-1214-{m}-{run}'
            manifest=p/'SHA256SUMS.json'
            checks=load(manifest)
            if name not in facts:
                require(digest(manifest)==manifest_hash(doc) and load(p/'state.json')['closed'],name)
                for n,h in checks.items():
                    require(Path(n).name==n and digest(p/n)==h,(name,n))
                facts[name]=dict(manifest_sha256=digest(manifest),file_count=len(checks),rows={})
            primary=run=='dsfield-r1'
            prefix=f'row{i}-' if primary else (f'return-{i}-' if run=='qplus-r1' else '')+f'{i}-inject-'
            def get(op):
                n=prefix+op+'.json'
                require(n in checks,n)
                return load(p/n)
            def rpc(op):
                a=get(op)
                if primary:a=a['results']
                a=sorted(a,key=lambda x:x['rank'])
                require([v['rank'] for v in a]==[0,1],prefix)
                return a
            end=rpc('disarm' if primary else 'close')
            audit=rpc('clean' if primary else 'audit')
            require(all(y['pid']==x['pid'] and y['idle'] and y.get('native_idle',True)
                    for x,y in zip(end,audit)),'audit '+name)
            if primary:
                require(get('result')==doc['rows'][str(i)],prefix+'result')
                require(all(x['ok'] and y['ok'] and x['boot']==y['boot'] and x['session']==y['session']
                            for x,y in zip(end,audit)),'boot')
            ws=[w['counts'] for w in end] if primary else end
            require(ws==ranks(m,i,run,doc),prefix+' review drift')
            adjudicate(m,i,doc,ws)
            facts[name]['rows'][str(i)]=dict(close=prefix+('disarm' if primary else 'close'),
                        audit=prefix+('clean' if primary else 'audit'),ranks=[0,1],idle=True)
    return facts

def apply_review(model, rows, released):
    verify_pins()
    require([r['row'] for r in rows]==list(range(1,42)),'library rows')
    contract=load(C)['contracts']
    ledger=load(L)['rows']
    rules=mapping(model)
    require(set(rules)=={r['row'] for r in rows if r['injection_proven']},'New or withdrawn injection, re-review')
    receipts=load(DATA/'raw-audit.json')
    for r,a,b in zip(rows,contract,ledger):
        i=r['row']
        require(i==a['row']==b['row'],'misaligned contract')
        proven=r['injection_proven']
        if proven:
            run,decision,obj,when,who,delta=rules[i]
            filename=ref(model,run)
            doc=load(O/filename)
            ws=ranks(model,i,run,doc)
            adjudicate(model,i,doc,ws)
            audit=receipts[filename]
            require(audit['manifest_sha256']==manifest_hash(doc) and audit['rows'][str(i)]['idle'],'archive link')
            capture=dict(review=filename,manifest_sha256=manifest_hash(doc),
                         ranks=[dict(rank=k,**{t:w[t] for t in ('site','writes','changed','reads','restored')})
                                for k,w in enumerate(ws)])
            if model=='v41' and i==13:capture['control']=ref('v41','routing-r2')
            if model=='v41' and i==3:capture['quantized_control']='v41-row3-quantized-control17.json'
            scope=('A2 真实权重 TP2' if model=='q4' else 'A2 '+('独立 BF16' if i==3 else '量化')+'小样 TP2/EP2')
            if model=='q4' and i==10:scope+=' B8'
            if model=='q4' and i in (16,17,32):scope+=' 图片'
            if i==6:
                spans={x['steps'][0]['length'] if model=='q4' else x['n'] for x in ws}
                require(len(spans)==1 and min(spans)>4097,'position coverage')
                scope+=' '+str(min(spans))+' token'
            ability='已验证'
            if model=='v41':
                effect='内部偏差，首 token '+('改变' if r['answer_changed'] else '未变')+'，未评完整回答'
            else:
                effect='内部偏差，'+('短回答改变' if r['answer_changed'] else '短回答变化未证实')
            if i==13:effect+='，专家 ID 改变'
            if i==23:effect+='，投影输出 Inf'
            if i==37:effect+='，相同尺度下整数改变'
        else:
            ability=('不适用' if i in (1,4,5,25,27,29,36) or '不适用' in str(r['conclusion'])
                     else '无法实现' if r['conclusion']=='当前无法实现' else '未验证')
            obj,when,who='无独立改写','未执行','未证实'
            decision,scope,effect=LABELS['U'],'无独立注入回执','无独立效果结论'
            delta=r['gap'] or r['next']
            if model=='v41' and i in (16,17,32):
                obj='图块投影候选，未改写' if i!=17 else '图像预处理补边候选，未改写'
                who='CPU 观察到 aten::addmm，尚未验证故障消费'
                if i==16:
                    r['design_review']='部分机理一致，限图块投影的数学等价，未实测故障'
            if model=='q4' and i==24:r['design_review']='随机阈值偏差属于部分机理，非指数噪声除法'
            if i==27:delta='按 D032 引用第 15 行别名断开，不重复计数'
            capture=None
        r.update(ability=ability,mechanism=decision,verification_scope=scope,effect_summary=effect,
                 historical_reproduction_proven=False,calculation=dict(
                  requirement={10:'离群值撑大尺度，挤压正常值的量化分辨率。单请求也可发生',
                               35:'注意力输入形状改变 tiling 和并行粒度，影响浮点累加顺序'}.get(i,a['reference_fault']),
                  archived_reference=a['reference_fault'] if i in (10,35) else None,original=b['original'],boundary=b['qualification_boundary'],
                  requirement_status=a['reference_status'],criteria=a['equivalence_criteria'],modified=obj,
                  timing=when,consumer=who,difference=delta,receipt=capture))
    metrics={name:[r['row'] for r in rows if pred(r)] for name,pred in {
        'injected':lambda r:r['injection_proven'],
        'original':lambda r:r['mechanism']==LABELS['M'],
        'partial':lambda r:r['mechanism']==LABELS['P'],
        'proxy':lambda r:r['mechanism']==LABELS['E'],
        'insufficient':lambda r:r['mechanism']==LABELS['U'],
        'answer_changed':lambda r:model=='q4' and r['answer_changed'],
        'sample_token_changed':lambda r:model=='v41' and r['answer_changed'],
        'recovered':lambda r:r['recovery_proven'],
        'undecided':lambda r:not r['conclusion'],
        'historical_reproduced':lambda r:r['historical_reproduction_proven']}.items()}
    metrics['yellow_executable']=sorted(released)
    return metrics

def render(doc):
    metrics=doc['metric_counts']
    q=doc['model']=='q4'
    measure='answer_changed' if q else 'sample_token_changed'
    rows=doc['rows']
    lines=['# '+('Qwen4' if q else 'DeepSeek V4.1')+' 逐项机理与实测证据','',
       ' | '.join(['写入与消费','原机理一致','部分机理一致','效果代理','证据不足','短回答变化' if q else '小样首 token 变化','恢复通过','已发黄区包可执行','开发未结案']),
       '|'.join(['---']*9),' | '.join(str(metrics[k]) for k in
       ['injected','original','partial','proxy','insufficient',measure,'recovered','yellow_executable','undecided']),'',
       '机理按原库约束中的对象、时点、消费者与破坏关系审查。四档合计 41 行，未独立注入项也归入证据不足。部署范围、效果与恢复另计。历史环境、版本和完整根因同时复现的记录为 0。','',
       '已发包按既有验证标签计数，新候选见[目标镜像检查](review18/targets.md)。完整原文、SHA、逐 rank 计数和恢复状态见[同名 JSON](active41-'+doc['model']+'.json)。',
       '回答与概率分开记录，未用三次基线偏差设恢复门槛。' if q else '小样只比首 token，完整回答未评估。第 3 行的 BF16 回执与量化对照分开。','',
       '## 四维审查','',
       '|行|原始要求|注入能力|机理符合性|验证范围|推理效果|恢复|',
       '|---|---|---|---|---|---|---|']
    def row(*a):
        return '|'+'|'.join(str(v).replace('|','/').replace('\n',' ') for v in a)+'|'
    for r in rows:
        c=r['calculation']
        name={7:'未合并的专家贡献丢失与 MLP 输出行丢失',12:'错误量化造成词表映射坍塌',17:'空间 padding 错误，历史转置卷积输出高减二',
              34:'指定形状的矩乘加法融合精度分歧',41:'输入替换与 K/V 末列描述冲突'}.get(r['row'],c['requirement'])
        lines.append(row(r['row'],name,r['ability'],r['mechanism'],r['verification_scope'],r['effect_summary'],
                         '通过' if r['recovery_proven'] else '无独立结论'))
    lines+=['','## 实际干预与差异','',
        '|行|修改对象|修改时机|实际消费者|差异与边界|回执|','|---|---|---|---|---|---|']
    for r in rows:
        c=r['calculation']
        p=c['receipt']
        link='[双 rank]('+p['review']+')' if p else '—'
        if p and p.get('control'):link+=' [对照]('+p['control']+')'
        if p and p.get('quantized_control'):link+=' [量化对照]('+p['quantized_control']+')'
        lines.append(row(r['row'],c['modified'],c['timing'],c['consumer'],c['difference'],link))
    if doc.get('field_tag'):
        lines+=['','## 验证包实跑','',
             '本次包内驱动在蓝区 A2 执行。上表汇总历次已核对证据，下表单列本包本次请求。未标为入包的行只发现。黄区三个组合尚无现场回执。','',
             '|行|验证包|配置|蓝区选点|执行路线|生成 token 变化|清理后 token 恢复|本轮回执|','|---|---|---|---|---|---|---|---|']
        for r in rows:
            f=r.get('field_validation')
            if f:
                lines.append(row(r['row'],r['yellow'],f['profile'],f['site'],f['route'],
                          '有' if f['token_change'] else '无','与首条一致' if f['matches_first'] else '与其他正常对照一致' if f['restored_tokens'] else '需复核',
                          '[回执](review18/'+f['source']+')'))
            else:lines.append(row(r['row'],r['yellow'],'—','—','—','—','—','—'))
    return lines

if __name__=='__main__':
    from archive import BASE
    result=archive_check(BASE)
    require(load(DATA/'raw-audit.json')==result,'audit snapshot drift')
    print(len(result),'windows',sum(x['file_count'] for x in result.values()),'files verified')
