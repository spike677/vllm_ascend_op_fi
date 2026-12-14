"""Read the full official model descriptors and resolve implementation sites without importing vLLM."""
from v4_1214 import *
import ast
import collections
import re

# Component, candidate, consumer, reuse, remaining binding, trigger, on-site delta
WORK={
 2:('out','wo_b.weight','输出投影 GEMM','权重快照','核验真实格式及预打包副本，跟踪权重读取并恢复','单序列 prefill','真实权重布局'),
 3:('mlp','gate_up 分离后的激活','down_proj 或融合第二次 GEMM','尾数截断','先识别共享专家与路由专家，融合边界不能按独立模块授予','共享专家和路由专家各一请求','A3 融合专家路径'),
 6:('rot','KV 旋转前 cos/sin 行','局部旋转算子','错行索引','对齐位置和有效 token，核对读入行','错行用两种位置，截断另用 8192 上限并覆盖 4095/4096/4097','真实长请求'),
 8:('comm','CP gather 后有效激活行','逆排列后的下游投影','行替换','按 CP 组、请求与有效行逆映射排除 padding，EP combine 单列','PCP>1，异长请求，取 restore 索引','TP8 切分核对'),
 10:('quant','逐请求 scale','真实量化 GEMM','批共享尺度','同一步至少两个不同请求，逐行对齐历史尺度','max_num_seqs≥2，异幅批请求','真实输入分布'),
 13:('router','非哈希层 gate.weight 与 router_logits','专家选择及 token_dispatch','量化噪声','MoE 父模块直接观察 F.linear，排除内部路由和哈希层，核对 top-k 到 dispatch','以实际 config.num_hash_layers 和父模块 hash 双重核验','A3 选择与 EP8 分发'),
 14:('kv','旋转后 KV 的有效 K 段','真实稀疏 Attention','WindowKV 页租约','SWA 先核对 K/V 是否共享，禁止把联合向量当独立 K，后验压缩缓存','跨块 prefill 加 decode，禁前缀复用','真实共享布局'),
 15:('out','写回前后的 ND view 与 base','同存储后续读取','alias_detach','先证明自然别名，不制造虚假消费者','含非连续 view 的真实调用','实际存储关系'),
 16:('vision','图像 patch','视觉投影','精度截断','检查是否真实卷积，线性 patch 不复用卷积资格','图文配置','无对应卷积'),
 17:('vision','patch 边缘 padding','视觉投影','空间 padding','先证实卷积的 padding 语义','边界尺寸图片','无对应卷积'),
 20:('out','wo_b 真实激活输入','量化或浮点投影','buffer_substitute','只换输入，明确指针、有效行和生命周期','两段激活，禁止跨请求','真实激活布局'),
 21:('quant','动态量化 weight_scale','npu_quant_matmul','scale 快照','只选有真实 scale 读取的层，核对所有派生副本','预热后 prefill','真实参数制品'),
 22:('rot','位置索引与 cos/sin','局部旋转算子','wrong_row','读写只限当前行和有效位置，保留 inverse 区分','prefill 与 decode','真实长序列'),
 23:('mlp','末层真实 down projection 最后有效行','下游 MoE 合并或残差','nonfinite_row','只改投影输出最后有效行，禁止直接改整个 MoE 返回','单序列无 padding，预先记录末层','完整末层与 A3 融合边界'),
 24:('sample','指数噪声 q','probs.div_(q).argmax','采样扰动','在采样父函数内跟踪 exponential_，核验 RNG 和流同步','temperature=1，固定 seed，禁止 greedy','A3 采样特化'),
 26:('out','attention 输出与目标 residual','下一层残差读取','目的区替换','核对输出和 residual 地址，不等同于原始 FIA 指针错误','独占单序列','A3 写回路径'),
 27:('out','复用 15 的 ND 别名','base 真实读取','alias_detach','单独核对别名条件，不能重复计数','同 15','与 15 同部署'),
 28:('attention','softmax 分母贡献','稀疏 Attention 归一化','分母重放参考','确认 TND 真实归一化点，输出缩放仅代理','跨块、非均匀 attention','A3 内核归一化'),
 32:('vision','patch 输入操作数','视觉投影','输入量化','确认算子形态，不能把 Linear 当卷积','图文配置','无对应卷积'),
 33:('attention','首 decode 分区及 S2','分区输出合并','Source105 参考','重新证实当前内核、ABI、形状与分区，禁止搬用老 tiling','首 decode 与多块 KV','实际 A3 内核'),
 34:('out','特定形状矩阵乘与加法','后续投影','split-K 仅作代理','同形状开关融合做对照并记录真实执行路径','命中原始 shape','真实融合实现'),
 35:('attention','复用 28 的分母贡献','稀疏 Attention 输出','分母重放','先核对与 28 对应关系','同 28','与 28 同部署'),
 38:('comm','HCCL 实参和通信组','Native 集合通信读取','通信入口对照','核对库 SHA、符号、预加载和实际 peer，不继承入口通过','TP2 all-reduce','A3 TP8/EP8'),
 39:('quant','矩阵乘内部累加值','下游真实数值算子','有限范围替换','验证乘加内部范围，对照输入和输出，保留溢出边界','高幅值输入，保持正常基线','A3 融合 GEMM'),
 40:('kv','slot_mapping、页号与源槽旧字节','稀疏 Attention 读取','WindowKV','先做块内错槽，再验跨块，只写请求独占页，校验两槽字节','跨块请求，禁前缀复用','共享页所有权'),
 41:('kv','41.tail_column 的 KV 尾列','稀疏读取','尾列扰动','D032，定位真实 K 布局末列及独占 slot，读完恢复，旧映射作废','单请求 prefill 后 decode','A3 布局核对')
}
BATCHES=[[23,22,6,24,13,2,21,3,10,38],[14,40,41,15,27,26,20],[8,28,33,34,35,39]]
def inspect(model):
    modern=model=='v41'
    base=ROOT/'.codex-tmp/ds14'
    if modern:
        profile=json.loads((OUT.parent/'composition-predictions-v3-20261212/deepseek_v41-026.json').read_bytes())
        paths={Path(t['path']).name:(Path(t['path']),t['sha256']) for t in profile['identity']['artifact_metadata']['w4a8']['evidence']}
    else:
        paths={k:(base/'v4-0731'/k,h) for k,h in [
            ('config.json','6c6cdc4a47e00e41137081429b95bd5c1cf91ba62e87309d1398431de7f4a8e1'),
            ('quant_model_description.json','4838a071aa32923328521f2e28c384da36f5bfa4bbada5f54d093c99d9cc5909')]}
    for path,h in paths.values():assert sha(path.read_bytes())==h
    config,quant=[json.loads(paths[k][0].read_bytes()) for k in ('config.json','quant_model_description.json')]
    text=config.get('text_config',config)
    image=base/('v0.32.0rc1-2bb' if modern else 'v0.30.0-61584')/'vllm_ascend'
    module='models/deepseek_'+model+'/model.py'
    attn='attention/'+('dsa_v41.py' if modern else 'dsa_v1.py')
    common='attention/dsa_v1.py'
    comm='ops/fused_moe/moe_comm_method.py'
    moe='DeepseekV41MoE' if modern else 'DeepseekV4MoE'
    mlp='DeepseekV41MLP' if modern else 'DeepseekV2MLP'
    functions={}
    def loc(file,function):
        if file not in functions:
            b=(image/file).read_bytes()
            tree=ast.parse(b)
            names={}
            for obj in ast.walk(tree):
                if isinstance(obj,ast.ClassDef):
                    names.update({obj.name+'.'+n.name:n.lineno for n in obj.body if isinstance(n,ast.FunctionDef)})
                if isinstance(obj,ast.FunctionDef):names[obj.name]=obj.lineno
            functions[file]=(names,sha(b))
        m,h=functions[file]
        return dict(file=file,line=m[function],function=function,sha256=h)
    chains={
        'router':[(module,moe+'.forward'),(comm,'MoECommMethod.fused_experts')],
        'mlp':[(module,mlp+'.forward'),(comm,'MoECommMethod._apply_mlp')],
        'rot':[(attn,'_apply_rotary' if modern else '_mla_prolog_single_stream')],
        'out':([(attn,'_project_output')] if modern else [])+[(common,'_forward_o_proj')],
        'attention':[(attn,'_forward_attention')],
        'kv':([(attn,'_project_kv'),(attn,'_write_swa_cache')] if modern else [(attn,'_write_kv_cache')])+[(attn,'_forward_attention')],
        'sample':[('sample/sampler.py','random_sample')],
        'vision':[('../vllm/models/deepseek_v41/common/mm_preprocess.py','load_image'),
                  ('models/deepseek_v41/vl_model.py','AscendDeepseekV41ForCausalLM._encode_image'),
                  ('models/deepseek_v41/vision.py','DeepseekV41ViT.forward'),
                  ('models/deepseek_v41/vision.py','DeepseekV41PatchEmbed.forward')] if modern else [],
        'comm':[(comm,'MoECommMethod.fused_experts'),(comm,'MoECommMethod.finalize')],
        'quant':[(common,'_forward_o_proj'),(common,'_mla_prolog_single_stream')],
    }
    focus={'mlp':('mlp','mlp.experts','mlp.shared_experts.down_proj'),'out':('self_attn.wo_b',),
        'router':('mlp.experts','mlp.gate'),'kv':('self_attn.kv_norm','self_attn.dsa_attn.swa_cache_layer'),
        'attention':('self_attn','self_attn.dsa_attn'),'comm':('@tp.all_reduce','mlp.experts'),
        'sample':('@sample',),'rot':('self_attn.kv_norm','self_attn.q_norm'),
        'quant':('self_attn.wo_b','self_attn.indexer.wq_b')}
    instance=BASE/('dcat-blue-1214-'+model+'-entry-r2')
    obs=(instance/'census14-end.json').read_bytes()
    assert sha(obs)==json.loads((instance/'SHA256SUMS.json').read_bytes())['census14-end.json']
    facts=json.loads(obs)
    matrix=json.loads((OUT/'matrix41.json').read_bytes())
    jobs=[]
    for i in [n for b in BATCHES for n in b]+[16,17,32]:
        group,candidate,consumer,reuse,logic,trigger,delta=WORK[i]
        state={8:'部署配置未启用 CP',10:'部署配置未启用多序列',24:'测试请求未触发随机采样',
               34:'部署配置未启用图模式',40:'测试请求未触发跨块写入',41:'D032 已指定尾列，待实测'}.get(i,'源码定位，待验证目标边界')
        if group=='vision':
            state='制品不具备，0731 无 vision_config'
            if modern:
                state='部署配置未启用，未验证'
                trigger='图像限额 1，保留视觉塔，非整倍边长 RGB 图片'
                candidate,consumer,reuse,logic={
                    16:('588 维 patch 的 Linear 计算','ViT 首个 block','低精度原语','卷积计算需另建投影精度代理'),
                    17:('ImageOps.pad 边缘','归一化与切块','边缘映射','卷积 padding 机理不适用，图像补边另列代理'),
                    32:('flatten 前 BF16 patches','patch_embed.proj','输入量化原语','输入量化可复用，卷积计算只能另列代理')}[i]
        chain=chains[group]
        if i==8:
            cp='attention/context_parallel/'+('dsa_v41_cp.py' if modern else 'dsa_cp.py')
            chain=[(cp,'_gather_and_restore_hidden_states')]
        if i==21:
            key='layers.2.attn.indexer.wq_b'
            assert quant[key+'.weight']==quant[key+'.weight_scale']=='W8A8_DYNAMIC'
            candidate=key+'.weight_scale，排除 FLOAT wo_b'
            logic='核对运行时 scale 地址与 QMM 第三实参，同步检查 FP32 副本是否被用到'
            chain=[('quantization/methods/w8a8/w8a8_dynamic.py','AscendW8A8DynamicLinearMethod.apply')]
        if i==38:
            commdir='distributed/device_communicators/'
            chain=[(commdir+'pyhccl.py','PyHcclCommunicator.all_reduce'),
                   (commdir+'pyhccl_wrapper.py','HCCLLibrary.hcclAllReduce')]
            logic='候选分支，核实实际 backend。hccl_quant.cpp:76，核对 send/recv、count、dtype、op、comm、stream、组和预加载 SHA'
        source=[loc(*path) for path in chain]
        sites=[]
        for key in facts[0]['modules'].keys()|facts[0]['events'].keys():
            if not any(key==hint or key.endswith('.'+hint) for hint in focus.get(group,())):continue
            counts={str(r['rank']):r['events'].get(key,{}).get('calls',0) for r in facts}
            sites.append(dict(module=key,calls=counts))
        jobs.append(dict(row=i,goal=matrix['rows'][i-1]['fault'],candidate=candidate,consumer=consumer,
              source=source,hints=[] if i in (8,38) else sorted(sites,key=lambda x:x['module']),reuse=reuse,work=logic,request=trigger,
              status=state,
              field_only=delta if 'A3' in delta or 'TP8' in delta or '真实' in delta else None))
    return dict(model=model,source_version=image.parent.name,full_config={k:text.get(k) for k in
         ('num_hidden_layers','hidden_size','num_hash_layers','n_routed_experts','sliding_window')},
         vision_config=bool(config.get('vision_config')),files={k:h for k,(_,h) in paths.items()},
         quant_entries=len(quant),wo_b=collections.Counter(v for k,v in quant.items() if k.endswith('.wo_b.weight')),
         observation=sha(obs),jobs=jobs)


def main():
    for name in ('v4','v41'):
        report=inspect(name)
        print(name,report['full_config'],report['wo_b'])
        dest=OUT/('development-'+name)
        dest.with_suffix('.json').write_bytes(pack(report))
        lines=['# '+name+' 源码与适配任务','',
            '完整配置 '+str(report['full_config'])+'。量化描述共 '+str(report['quant_entries'])+' 项。wo_b 权重 '+str(dict(report['wo_b']))+'。四层小样仅提供候选，调用次数不能证明目标张量被读。','',
            '分批次顺序见表。仅 A3 专属路径、TP8 实机、真实权重与闭源差异留现场。V4.1 的哈希层数从运行时解析，缺值不得默认 0。视觉分支以实际算子判断。','',
            '|行|拟破坏关系 / 候选 → 消费者|蓝区源码位置|复用及开发|触发|当前状态|现场边界|',
            '|---:|---|---|---|---|---|---|']
        for r in report['jobs']:
            chain=' → '.join(f"{z['file']}:{z['line']} {z['function']}" for z in r['source'])
            lines.append('|{}|{} · {} → {}|{}|{} · {}|{}|{}|{}|'.format(r['row'],r['goal'],r['candidate'],r['consumer'],
                chain or '完整配置无视觉塔',r['reuse'],r['work'],r['request'],r['status'],r['field_only'] or '蓝区继续核对'))
        dest.with_suffix('.md').write_bytes(('\n'.join(lines)+'\n').encode())


if __name__=='__main__':main()
