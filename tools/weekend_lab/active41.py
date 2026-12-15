"""Per-library-row worklist for actual yellow deployments. No forecast counts as a result."""
from v4_1214 import OUT,P,pack,json
from collections import Counter

NEXT={
1:'核对启动 rope_scaling 与模型配置，另建错误配置对照',2:'锁定实际 INT8 投影和有效物理区，追踪 QMM 读取',
3:'找到门控乘法输入，核对共享专家与激活算子消费者',4:'在制品构建阶段对照校准集与量化参数清单',
5:'对照实际旋转算子的 NeoX 与 interleave 模式，核实选型',6:'长请求对照 4095、4096、4097 的表行与旋转输出，排除普通错行',
7:'追踪实际 MLP 结果到残差合并',8:'在 CP 恢复点保留有效行、padding 和请求归属',
9:'证明 DQ 整数饱和、对应尺度和实际 QMM 读取',10:'以原始激活和新尺度重编码，核对分辨率损失与真实消费。批内变体另查调度',
11:'对照激活重编码整数与实际读者',12:'核对真实词表分片，非归属 rank 零写，追到 logits',
13:'关联非哈希路由分数、选择 ID 和 dispatch 输入',14:'关联旋转后 K 和真实 cache 写入、后续读',
15:'记录别名偏移和生命周期，证明写入未到达读者',16:'真实图片，核对卷积累加精度与结果消费',
17:'真实图片，对照空间边界和 padding 读者',18:'缩放实际归一化 API 输出，关联下游使用',
19:'在实际投影核对累加轨迹，区别于投影输出扰动',20:'在实际读取前替换输入内容，读后逐字节恢复',
21:'核对真实 scale 与派生副本，记录实际 QMM 参数和双份恢复',22:'同一查询位置改读前一行旋转表，记录实际旋转输出',
23:'在投影输出处验证非有限值传播，区别于内部溢出',24:'固定随机种子，核对指数噪声除法和采样 token',
25:'核对独立 HCCL 工具入口及通信组，不能套用第 38 行',26:'核对实际 attention 输出与残差目的区',
27:'沿用第 15 行别名验证，引用同一原件',28:'核对 softmax 内部归一化分母及重放位置',
29:'核对 310P 专有硬件分支',30:'在归一化计算中核对方差、分母及输出',
31:'关联原始 scale 和 QMM 实际接收值',32:'真实图片，核对卷积操作数精度和消费者',
33:'实际分页 decode，核实 launch、内核 ABI、布局及有效块',34:'用原始形状和融合开关做差分，单列代理偏差',
35:'固定同一注意力输入与有效序列，分开检查 4096 与 91 的分块、tiling 和累加顺序',36:'按部署记录核对 BIOS，不修改硬件设置',
37:'核对舍入整数与真实 QMM 消费',38:'核对 TP 组与实际通信读者，Native 需动态库和 SHA',
39:'核对内部累加上限和实际乘加分段',40:'核对原槽、错槽、真实后续读取和双槽恢复',
41:'补齐原始错误与当前 K 缓存尾列实现的对应证据，不套用第 20 行'}
CONFIG={1,4,36}
REUSE={27:15}
Q4={7:'b3.row7.mlp_contribution_loss',13:'q4.row13.router_quant_noise',38:'b3.row38.communication_quant.entry'}
def load(p):return json.loads(p.read_bytes())

def build(model):
    q=model=='q4'
    contracts=load(P.parent/'fault-contracts-41.json')['contracts']
    library=load(OUT/'matrix41.json')['rows']
    doc=load(OUT/'q4-survey-r4-bindings-v4.json')
    matches=doc['regression']
    trial='dcat-blue-1214-q4-qproduct-r4-review.json'
    product=load(OUT/trial)
    inc='dcat-blue-1214-v41-increment-r4-review.json'
    kit=load(OUT/inc)
    assert kit['completed'] and product['complete']
    cases={x['row']:x for x in load(OUT/'increment/v41.json')['cases']}
    assert set(cases)==set(map(int,kit['rows']))
    # Chronology is explicit. Alphabetical order used to put qfollow before the original qkv refusals.
    reviews=[f for group in ('qkv','qroles','qfollow','qbatch','qvision','qround','qhccl','qspec') for f in sorted(
        OUT.glob('dcat-blue-1214-q4-'+group+'-r*-review.json'),key=lambda p:int(p.stem.split('-')[-2][1:]))]
    rows=[]
    for i,(c,l) in enumerate(zip(contracts,library),1):
        assert c['row']==l['row']==i
        scope='需核实'
        site=c['logical_object'] if i not in (12,41) else {12:'lm_head 词表行',41:'原位置待核'}[i]
        method=NEXT[i]
        conclusion=None
        blue='尚无闭环证据'
        reason=l['reason']
        todo=NEXT[i]
        yellow='通用包待交付，现场身份待核' if q else '未交付'
        evidence=[]
        mapped={k:matches[k]['state'] for k in l['variants'] if k in matches} if q else {}
        if i in CONFIG or i==5:
            scope='部署配置' if i!=5 else '架构选型'
            conclusion='配置类'
            reason=''
            blue='配置审查'
            yellow='配置对照'
        elif i in REUSE:
            conclusion='复用第 '+str(REUSE[i])+' 行'
            scope='同一机理'
            reason='随对应行验收'
            yellow='随对应行'
        elif i==35:
            scope='注意力形状与 tiling'
            site='Attention 累加顺序'
            reason='第 28 行为分母重放，不能证明输入形状改变了 tiling 和浮点累加顺序'
            blue='缺同一有效输入的分块对照'
            yellow='仅发现'
        elif i==29:
            scope='限 310P'
            blue='A2 非 310P'
            reason='蓝区实测硬件为 A2，目标专有分支不适用'
            conclusion='硬件不适用'
            yellow='核对目标硬件'
            evidence=['../fault-contracts-41.json']
        elif q and i in Q4:
            scope='真实权重 TP2 文本'
            method=Q4[i]
            v=product['passed'][method]
            assert v['audit']=='idle' and all(t[0] and t[1] and not t[2] for t in v['counts'].values())
            blue='写入、消费、清理、审计通过。文字'+('变化' if v['comparison']['text_changed'] else '不变')+'，清理后文字恢复'
            detail=load(OUT/'q4-product-effects17.json')['rows'][str(i)]
            assert detail['tokens_restored'] and detail['audit']=='idle'
            blue+='，4 token 恢复，logprob 基线波动'
            if detail['text_changed']:
                conclusion='限定范围实现'
                reason='仅 TP2 文本。概率未逐位复原'
                todo='核对 A3 实际部署路径'
            else:
                reason='路由分数已改写并读取。缺同输入的原始选路 ID 对照，文字未变化'
                todo='对照未改写选择结果与 dispatch 消费'
            evidence=[trial,'q4-product-effects17.json']
        elif q and i in (2,21,9,11,20,31,37):
            site='language_model.model.layers.3.self_attn.qkv_proj'
            scope='TP2 INT8 NZ'
            reason={2:'旧 o_proj 是 BF16，双 rank 在写入前拒绝',21:'旧配方缺少受支持的 scale 目标'}.get(i,'须核对实际量化输入和消费者')
            blue='实权重普查命中 INT8 QKV，等待实测复核'
            evidence=['q4-survey-r4-bindings-v4.json','dcat-blue-1214-q4-qkv-r1-input.json']
            method={2:'INT8 饱和加 96',21:'破坏权重尺度及存在的 FP32 副本',9:'缩小激活尺度并饱和',
                11:'激活重新编码',20:'实际 QMM 读取前替换末行，读后原址恢复',
                31:'交付给 QMM 的逐 token 尺度除以 256',37:'尺度放大 64 倍并向下舍入'}[i]
        elif not q and i in cases:
            v=kit['rows'][str(i)]
            assert v['variant']==cases[i]['variant'] and v['before']==v['after']
            scope='小样 TP2/EP2'
            site=v['site']['site']
            method=v['variant']
            blue='写入、消费、恢复通过。首 token '+('变化' if v['fault']!=v['before'] else '不变')
            yellow='yellow-kit-v41-r3 清单 '+str(i)
            evidence=[inc,'increment/v41.json']
            conclusion='待黄区验证'
            reason='尚缺真实权重、A3 分支和八 Worker 实测'
            todo='在真实实例重选位，核对归属、消费及恢复'
            if i in (10,23):
                conclusion='效果代理'
                reason={10:'QMM 前只放大尺度，整数不变，缺重新编码与挤压证据',23:'投影输出非有限，未证明内部累加溢出'}[i]
                todo=NEXT[i]
        elif not q and i in (3,13,22):
            v,=[v for v in l['models']['v41']['variant_details'] if v['stage']=='小样开发']
            proof=load(OUT/v['evidence'])['proofs'][v['name']]
            assert proof['exact'] and proof['audit']=='idle'
            scope='非哈希 MoE 小样' if i==13 else '独立 BF16 小样'
            method=v['name']
            site=proof['site']
            blue='开发位置通过，未迁入清单'
            evidence=[v['evidence']]
            reason='尚缺完整量化部署和现场解析规则'
            todo=NEXT[i]
        elif i in (16,17,32):
            reason='当前文本窗口没有执行视觉塔，需图片及实际权重'
        elif i==25:
            reason='负责人决定不支持独立 HCCL 故障工具'
            scope='独立外部工具'
            site='独立通信通道'
            method='不提供替代机制'
            blue='未执行'
            conclusion='不支持'
            yellow='不提供'
            todo='保留原库记录，不复用第 38 行'
        elif i==41:reason='历史映射已撤销，尚缺原文对应关系'
        if q:
            for f in reviews:
                result=load(f)['rows'].get(str(i))
                if not result:continue
                evidence.append(f.name)
                blue=result['description']
                site=result.get('site',site)
                if result.get('site') and scope=='需核实':scope='TP2 真实权重文本'
                reason=result['gap']
                todo=result['next']
                conclusion='限定范围实现' if result.get('accepted') else None
                method={3:'共享专家门控输入截短尾数',6:'从位置 4096 起改取周期内的表行',
                    10:'按实际合批的激活最大值共享尺度，逐请求核对 QMM 参数',
                    12:'将首个基线 token 的本地词表行置零',14:'旋转后 K 按 token 量化并回读',
                    15:'GDN 首次 decode 在私有副本更新，次步读取原槽',26:'QSA 输出误写到同层残差副本，消费后放弃副本',
                    18:'q_norm 返回值放大 256 倍',19:'词表投影按 32 段低精度逆序累加',
                    22:'从第二个位置起改取前一表行',30:'q_norm 二阶矩放大 64 倍',
                    39:'词表投影 K 从 2048 截到 32',40:'本请求同块末两槽互换写入',
                    41:'V 末列置零，按 D032 核对'}.get(i,method)
                if i==41:
                    conclusion=None
                    reason+='。原始故障与 D032 对应关系待核'
        rows.append(dict(row=i,fault=l['fault'],applicability=scope,position=site,method=method,blue=blue,
            yellow=yellow,a3='无现场回执',conclusion=conclusion,gap=reason,next=todo,evidence=evidence,resource_state=mapped))
        from axes17 import split
        r=rows[-1]
        r.update(split(r,q))
        if not q:
            if i in (3,6,8,13,14,15,16,17,20,22,26,28,32,33,34,37,39,40,41):
                r['evidence'].insert(0,'v41-scope17.md')
            if i in (16,17,32):
                r.update(gap='视觉塔使用 Linear PatchEmbed，CPU 记录为 addmm。当前实例为纯文本',next='独立图像请求，辨别线性投影与卷积故障边界')
            if i==8:r.update(gap='本次 PCP 未打开，未执行 hidden_restore_idx 的 index_select')
            if i==34:r.update(gap='eager 关闭图编译。未排除底层显式融合')
            if i==37:r.update(conformance='旧路径同时放大尺度 64 倍，舍入影响待隔离')
            for f in sorted(OUT.glob('dcat-blue-1214-v41-dswin-r*-review.json'),key=lambda p:int(p.stem.split('-')[-2][1:])):
                proof=load(f)['rows'].get(str(i))
                if not proof:continue
                r.update(proof['axes'])
                r.update(blue=proof['description'],position=proof['site'],method=proof['method'],
                         gap=proof['gap'],conclusion=None if i==41 else '限定范围实现',
                         applicability='四层量化小样 TP2/EP2',
                         next='现场核对真实消费和恢复' if i!=41 else NEXT[41])
                if i==37:r.update(yellow='r3 仅提供旧复合变体')
                r['evidence'].append(f.name)
        if q and i==37 and any('qround-' in p for p in evidence):
            r.update(method='保持原始 per-token scale，匹配最近舍入的整数改用 floor')
            if r['injection_proven']:
                r['conformance']='同输入、原尺度就地引用，仅局部向下舍入；历史 trunc 对负数不同'
                r['gap']='当前验证 floor，未声称旧配置 trunc 等价。旧窗口的文字变化伴随尺度放大'
                r['next']='现场核对量化方法、尺度和实际读取'
        if q and i==8:r.update(gap='本部署 PCP 未开启，预填充恢复行未出现',next='独立 PCP 配置，核对 hidden_restore_idx 与实际 padding')
        if q and i==34:r.update(gap='eager 已禁用图编译，显式融合的实际调用仍待核对',next='对照实际 dispatch、形状和融合开关')
        if q and i in (8,24,28,33,34):r['evidence'].insert(0,'q4-scope17.md')
        scan=OUT/'dcat-blue-1214-q4-qspec-r2-review.json'
        if q and i in (24,34) and scan.exists():
            run=load(scan)['observations']['24']['observe']['end']
            assert len(run)==2 and all(not w['writes'] and w['restored'] for w in run)
            assert all([a['forward_index'] for a in w['random_calls']]==list(range(1,9)) for w in run)
            assert all(w['sampling_function']['source_sha256']=='bb47a7b5285fe266a3119b254ed53dd6bb0eead44e1d37f991e9b772b30ecf3a'
                       and w['sampling_function']['name']=='_categorical_sample_main' for w in run)
            r['evidence'].append(scan.name)
            if i==24:r.update(position='V2 sampler 的 KernelOverride',blue='贪心与随机各 4 步，两 rank 皆为 categorical',
                gap='实际后端按累计概率选取，无逐词指数噪声除法',
                next='仅切换至约定指数噪声实现后另验，保留现有部署')
            if i==34 and all(not w['ops'] for w in run):
                r.update(blue='各 8 次前向，监测名单无命中',gap='eager 已关图编译，调度清单空，未排除隐藏融合')
        if q and i==33:
            r.update(gap='单页 decode 位置 23–25，未得当前归并 ABI 和跨块条件')
            r['evidence'].append('dcat-blue-1214-q4-qspec-r1-review.json')
        if q and i==23 and r['injection_proven']:
            r.update(method='实际词表投影输出置 Inf，核对聚合后对应列',conclusion='效果代理')
        if q and i==28 and r['injection_proven']:
            r.update(method='重算首个因果行并重放一次分母贡献，核对门控读取')
        if q and i==38 and r['injection_proven'] and 'qhccl-' in evidence[-1]:
            r.update(method='BF16 私有发送缓冲按 absMax/127 做 INT8 量化及反量化')
            if r['recovery_proven']:r['conclusion']='限定范围实现'
        elif i==38 and r['injection_proven']:
            r['gap']='TP 入口已验证，B.3 为 INT2，原库要求 INT8。缺原精度库与 HCCL 调用实测'
            r['next']=NEXT[38]
        if q and i==26 and r['injection_proven']:
            r.update(gap='实测写入私有残差副本，未证明 FIA 原生输出地址错误',next='追查实际输出缓冲与 residual 的地址及读写时序')
        if q and i==41 and r['injection_proven']:
            r.update(gap='实际改写 V 末列，历史 K 末列及输入替换描述冲突',next=NEXT[41])
        if q and i==39 and r['injection_proven']:
            r.update(conclusion='效果代理',gap='缩短 K 改变了输入贡献，未证实累加器范围异常或溢出',next=NEXT[39])
        if q and i in (16,17,32) and r['injection_proven']:
            r.update(applicability='真实权重 TP2 图片',method={16:'卷积操作数降精度，以 FP16 执行',17:'卷积前左上补零',32:'仅输入经 E4M3 舍入'}[i])
        if q and i==10 and r['injection_proven']:r['applicability']='真实权重 TP2 B8'
        if q and i==24 and scan.exists():
            r.update(conclusion='原机理在本部署中不存在',applicability='V2 categorical 内核直接比较随机阈值',
                     gap='已观察 _categorical_sample_main。未调用指数噪声除法，阈值扰动尚无独立闭环',
                     next='固定概率和 seed，只改变采样阈值，验证首次跨越阈值的 token 和恢复。作为部分机理单列')
        if not q and i in (16,17,32):
            vision=load(OUT/'vision-cpu.json')
            assert vision['source_sha256'][1]=='b40a59a5a3bb8adf47cbcfaf024bc1d557db9dcf3ba89a519a6591f5906d9562'
            assert vision['projection']['operator']==['aten::addmm'] and vision['exact_equal']
            gap={16:'非重叠图块投影等价于核大小等于步长的卷积，未改变硬件累加位宽',
                 17:'普通宽高比走灰色 ImageOps.pad，极宽图走 resize。Aligner 的 F.pad 位于投影后，不能代替原卷积补边',
                 32:'图块投影可观察输入和权重，未验证低精度格式转换和实际 addmm 消费'}[i]
            r.update(conclusion=None,applicability='视觉候选，需带视觉塔与真实图片',
                position='mm_preprocess.load_image' if i==17 else 'DeepseekV41PatchEmbed.proj',
                blue='CPU 图片预处理与投影，未做视觉 NPU 注入',method='14×14 图块展平至 588 后投影至 1024',
                gap=gap,next={16:'单独控制图块投影精度，验证下一层读取',17:'非方形图片对照补边与极宽图分支，追踪边缘图块到投影输出',
                            32:'固定一侧精度，分别测试 E4M3 与 E5M2，核对原始边界'}[i],
                conformance='候选，尚无现场注入',yellow='仅发现，不能写入')
            r['evidence'].append('vision-cpu.json')
        if not q:
            trial=OUT/'dcat-blue-1214-v41-dsfield-r1-review.json'
            if trial.exists():
                doc17=load(trial)
                assert doc17['completed'] and not doc17['qualification_granted']
                sample=doc17['rows'].get(str(i))
                if sample:
                    r['yellow']+='。候选入口 site17.py --row '+str(i)
                    r['evidence'].append(trial.name)
                    if i==13:
                        assert all(c['producer']==c['selected_input'] and not c['hash_routing'] and c['reads']==1
                                   and c['writes']==1 and c['changed']>0 and c['ids'] and c['weights'] for c in sample['counts'])
                        r.update(conclusion='限定范围实现',blue='量化小样双 rank 读取、选路、dispatch、恢复通过',
                                 gap='仅确认非哈希路由输入改写与消费，真实专家分布待核',
                                 next='A3 核对实际选路、派发和专家分片')
            for f in sorted(OUT.glob('dcat-blue-1214-v41-dsrope-r*-review.json'),key=lambda x:int(x.stem.split('-')[-2][1:])):
                proof=load(f)['rows'].get(str(i))
                if not proof:continue
                assert i in (6,15)
                r.update(proof['axes'])
                r.update(blue=proof['description'],position=proof['site'],method=proof['method'],
                    gap=proof['gap'],conclusion='限定范围实现',applicability='四层量化小样 TP2/EP2，最大上下文 8192',
                    next='独立验证现场分派、分片和恢复')
                r['evidence'].append(f.name)
            if i==3:
                zero='v41-row3-quantized-control17.json'
                control=load(OUT/zero)
                assert control['zero_bytes']==73728 and not control['quantized_injection_proven']
                r.update(gap='量化小样的共享专家融合输出在两个 rank 都为零，BF16 试验独立计入',
                         next='在非零的真实量化权重上检查 SwiGLU 码值和 down_proj 输入')
                r['evidence'].insert(0,zero)
            if i==22:
                for f in sorted(OUT.glob('dcat-blue-1214-v41-dsrow-r*-review.json'),key=lambda x:int(x.stem.split('-')[-2][1:])):
                    proof=load(f)['rows'].get('22')
                    if not proof:continue
                    r.update(proof['axes'])
                    r.update(blue=proof['description'],position=proof['site'],method=proof['method'],
                        gap=proof['gap'],conclusion='限定范围实现',applicability='量化 TP2/EP2 小样，64 token 联合 KV 旋转',
                        next='按现场实际消费者确认，保留 BF16 Q 路径独立记录')
                    r['evidence'].append(f.name)
            if i in (26,28):
                trial_name='dsdest' if i==26 else 'dsmass'
                for f in sorted(OUT.glob('dcat-blue-1214-v41-'+trial_name+'-r*-review.json'),key=lambda x:int(x.stem.split('-')[-2][1:])):
                    proof=load(f)['rows'].get(str(i))
                    if not proof:continue
                    r.update(proof['axes'])
                    r.update(blue=proof['description'],position=proof['site'],method=proof['method'],
                        gap=proof['gap'],conclusion=None,applicability='量化 TP2/EP2 小样，投影层私有目的区',
                        next='确认原生 FIA 输出地址与历史错误的关系')
                    if i==28:r.update(conclusion='限定范围实现',applicability='量化 TP2/EP2 小样，首个因果位置',
                                      next='现场核对有效行、sink、归一化和消费者')
                    r['evidence'].append(f.name)
        if q and i==26:
            dest='dcat-blue-1214-q4-qdest-r1-review.json'
            job=load(OUT/dest)
            assert job['complete'] and not job['qualification_granted']
            pair=job['rows']['26']
            from qchecks17 import validate
            for phase in ('observe','inject'):
                assert [w['rank'] for w in pair[phase]['ranks']]==[0,1]
                for w in pair[phase]['ranks']:validate(i,w,phase=='inject')
            assert r['injection_proven'] and r['recovery_proven']
            r.update(method='让 GBSA 的 out 直接指向残差副本，镜像投影输出后交由下游合并',
                     position='第 3 层 GBSA 解码，KV 长度 128',conclusion='限定范围实现',
                     blue='双 rank 地址、实写、合并读取、原缓冲、审计及 4 个 token 恢复通过',
                     conformance='显式 out 的目的区重定向，未核实历史 FIA 内部越界',
                     gap='以 GBSA 限定实测，未证明 FIA 越界',next='在现场验证相同算子签名和残差位置')
            r['evidence'].append(dest)
        if i==41:
            r['evidence'].append('boundary17.md')
            r['next']='分别核对原文的 K 末列、V 末列与输入替换语义，禁止按相同编号推定对应'
        if i==8:
            assert not r['injection_proven']
            r.update(conclusion='部署未启用',applicability='本次 TP2、PCP1，未部署 CP 恢复组',
                     position='hidden_restore_idx',blue='配置核对及恢复分支源码审查',
                     gap='PCP2 与 TP2 至少需 4 个 Worker，现部署不生成恢复索引',
                     next='独立 PCP 配置核对有效行、padding 和重排读者',yellow='仅核对 PCP 启用条件')
            r['evidence'].append('boundary17.md')
        if q and i in (8,33,34):
            filename='dcat-blue-1214-q4-qboundary-r1-review.json'
            trace=load(OUT/filename)
            assert trace['complete'] and set(trace['windows'])=={'128','512','2304'}
            for window in trace['windows'].values():
                assert len(window['ranks'])==2 and all(x['reads']==3 and not x['writes'] and x['restored'] for x in window['ranks'])
            r['evidence']+=['boundary17.md',filename] if i!=8 else [filename]
            if i==8:r['blue']='三组请求各 4 步，PCP 均未开启'
            if i==33:
                r.update(conclusion=None,applicability='当前 QSA 的 GBSA 路径',
                         position='generic_block_sparse_attention_out',method='三组跨页时核对映射、显式 out 和 LSE',
                         blue='每 rank 9 次解码，1→2、4→5、18→19 页，LSE 长度 0',
                         gap='当前 BF16 稀疏 GBSA 与旧 FP16 内核 ABI 不同，接口没有分区累加控制',
                         next='核对 torch_npu 参数和 CANN 公开内核的 tiling、分区与归并。缺内核证明时保持未结案',yellow='仅核对实际分派')
            if i==34:
                r.update(conclusion='部署未启用',applicability='当前 eager 路径',
                         position='量化 QKV、注意力 GEMM 和词表投影',method='核对融合条件及调用输入',
                         blue='实际记录 QMM、GEMM 和无偏置 linear',yellow='仅核对构建和形状',
                         gap='缺少 MatmulAtomicAddUbFusion 的原形状和在线编译对照',
                         next='原形状、相同输入、在线编译和二进制构建对比')
    assert len(rows)==41
    for r in rows:r['disposition']=r['conclusion']
    counts=dict(Counter(r['disposition'] or '未结论' for r in rows))
    hits=[r['row'] for r in rows if r['injection_proven']]
    record=dict(model=model,counts=counts,injection_rows=hits,rows=rows,qualification_granted=False)
    from mechanism18 import apply_review,render
    metrics=apply_review(model,rows,[] if q else cases)
    delivery=OUT/'field18'/'release.json'
    if delivery.is_file():
        from v4_1214 import sha
        published=json.loads(delivery.read_bytes())
        if published.get('schema')!='yellow-field-18' or published['qualification_granted']:
            raise ValueError('FIELD_RELEASE')
        bundle=published['models'][model]
        if sha((delivery.parent/bundle['zip']).read_bytes())!=bundle['zip_sha256']:
            raise ValueError('ZIP_DRIFT')
        receipts={}
        for entry in bundle['windows']:
            p=OUT/'review18'/entry['review']
            if sha(p.read_bytes())!=entry['review_sha256']:raise ValueError('REVIEW_DRIFT')
            meta=json.loads(p.read_bytes())
            if not meta['closed'] or meta['zip_sha256']!=bundle['zip_sha256']:raise ValueError('WRONG_SESSION')
            for k,x in meta['rows'].items():
                if int(k) in receipts or x['version']!=bundle['versions'][k] or not x['observed']:raise ValueError('ROW')
                receipts[int(k)]=dict(source=entry['review'],version=x['version'],route=x['route'],provisional=x['provisional'],
                        profile=meta['profile'],site=x['site'],scope=bundle['blue_scope'],
                        token_change=bool(x['phases']['inject']['changed']),
                        matches_first=x['phases']['inject']['restored_tokens'],
                        restored_tokens=bool(x['phases']['inject'].get('health_exact_controls',
                                                x['phases']['inject']['restored_tokens'])))
        if sorted(receipts)!=bundle['packaged']:raise ValueError('UNPROVEN_PACKAGE')
        metrics['yellow_executable']=sorted(receipts)
        record['field_tag']=bundle['tag']
        for r in rows:
            i=r['row']
            r['field_validation']=receipts.get(i)
            r['yellow']=bundle['tag']+(' 暂定' if receipts[i]['provisional'] else ' 可执行') if i in receipts else '仅发现，未入包'
        metrics['field_provisional']=[i for i in metrics['yellow_executable'] if receipts[i]['provisional']]
        metrics['field_token_changed']=[i for i in metrics['yellow_executable'] if receipts[i]['token_change']]
        metrics['field_token_matches_first']=[i for i in metrics['yellow_executable'] if receipts[i]['matches_first']]
        metrics['field_token_restored']=[i for i in metrics['yellow_executable'] if receipts[i]['restored_tokens']]
    record['disposition_counts']=counts
    for row in rows:
        if row['injection_proven']:row['conclusion']=row['mechanism']
    record['counts']=dict(Counter(r['conclusion'] or '未结论' for r in rows))
    record['mechanism_counts']=dict(Counter(r['mechanism'] for r in rows))
    record['ability_counts']=dict(Counter(r['ability'] for r in rows))
    record['metrics']=metrics
    record['metric_counts']={k:len(v) for k,v in metrics.items()}
    if q:
        record['inventory']=dict(counts=doc['counts'],unassigned={k:v['state'] for k,v in matches.items()
          if not any(k in r['resource_state'] for r in rows) and k!=Q4[13]})
        record['rows'][12]['resource_state'][Q4[13]]=matches[Q4[13]]['state']
        assert sum(len(r['resource_state']) for r in rows)+len(record['inventory']['unassigned'])==len(matches)
    name='active41-'+model
    (OUT/(name+'.json')).write_bytes(pack(record))
    lines=render(record)+['','## 开发与现场状态','',
             '本表记录开发进度。机理结论见上表。开发未结案按尚无处置结论的行统计。','',
             '|行|蓝区记录|后续工作|A3|','|---|---|---|---|']
    for r in rows:
        lines.append('|'+'|'.join(str(r[k] or '—').replace('|','/').replace('\n',' ') for k in ('row','blue','next','a3'))+'|')
    (OUT/(name+'.md')).write_bytes(('\n'.join(lines)+'\n').encode())
    print(name,record['metric_counts'])
if __name__=='__main__':
    for name in ['q4','v41']:build(name)
