"""Offline contract crosswalk. Every symbol and SHA comes from the target image archives."""
from pathlib import Path
import ast
import re
import json
from functools import lru_cache
from pack18 import O,FIELD,STAGE,paths,sha,pack,read_zip
from source18 import dirs
from active41 import NEXT

# object, actual consumer to confirm, method to locate
ROWS="""1|启动 RoPE 参数|位置表构建|rotary|rope
2|量化投影 INT8 存储|真实量化矩乘权重实参|apply|npu_quant_matmul
3|共享专家门控激活|下降投影|forward|silu
4|离线校准集|量化制品加载|quant|weight
5|RoPE 交错模式|旋转计算|rotary|rope
6|4096 边界回绕|实际旋转的 cos/sin|rotary|rope
7|MLP 行贡献|后继残差加法或超连接|forward|mlp
8|CP 去填充行|hidden_restore_idx 关联后的读取|restore|hidden_restore_idx
9|激活尺度与饱和整数|量化矩乘|apply|npu_dynamic_quant
10|合批共享尺度和缩小有效位宽|按请求分行的量化矩乘|apply|npu_dynamic_quant
11|激活重编码|QMM 数值输入|apply|npu_quant_matmul
12|本地词表权重|投影、真实词表聚合|forward|lm_head
13|MoE 路由分数|选择 ID、分发和实际输出|select_experts|router_logits
14|旋转后 K|真实缓存注意力|forward|cache
15|私有副本与别名写|后续读取原存储|forward|cache
16|图块投影操作数精度|视觉编码器|forward|patch
17|图像边界预处理|展平图块和投影|load_image|pad
18|归一化结果|下一算子|forward_oot|rms_norm
19|分片矩乘累加|词表汇聚|forward|lm_head
20|投影输入缓冲|矩乘输入|apply|npu_quant_matmul
21|持久 weight_scale|量化矩乘尺度参数|apply|weight_scale
22|旋转表前一行|旋转后的 Q 或 KV|rotary|rope
23|非有限投影输出|汇聚后词表或专家残差|forward|down_proj
24|随机采样源|采样结果|random_sample|exponential_
25|独立通信工具|不新增替代项|all_reduce|all_reduce
26|输出目的区|真实残差读取|forward|out
27|同 15 的别名问题|复用 15，独立计数为零|forward|cache
28|首键重复归一化|下游门控或逆旋转|forward|attention
29|指定设备实现|仅核设备类型|device|device
30|RMS 二阶矩|归一化下游|forward_oot|rms_norm
31|量化尺度传递|矩乘尺度实参|apply|npu_quant_matmul
32|图块输入精度|视觉投影|forward|patch
33|分页解码归并|注意力输出及分区顺序|forward|attention
34|MatMul 与 Add 融合|指定形状的编译图|apply|matmul
35|Attention 输入形状与浮点累加顺序|核实 4096 和 91 真实 tiling、分块与有效行|forward|attention
36|主机 BIOS|不在模型内改写|device|device
37|原尺度固定的舍入|矩乘读取量化值|apply|npu_dynamic_quant
38|TP 通信输入|实际 collective 及返回|all_reduce|all_reduce
39|累加器范围|词表汇聚与后继读取|forward|lm_head
40|有效缓存槽|请求的注意力读|forward|cache
41|末列或输入替换|原始对象待查|forward|cache"""
R={int(x[0]):x[1:] for x in (l.split('|') for l in ROWS.splitlines())}
A='vllm_ascend/'
MOE={3,7,13,23}
ATT={6,14,15,22,26,27,28,33,35,40,41}
QMM={2,9,10,11,20,21,31,34,37}

def read(p):return json.loads(p.read_bytes())

@lru_cache(None)
def source(m,f):
    p=STAGE/m/f
    if not p.exists():return None
    raw=p.read_bytes()
    doc=raw.decode('utf-8-sig')
    tree=ast.parse(doc)
    functions=[n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
    return sha(raw),doc.splitlines(),functions

def locate(m,names,terms,fn,limit=5):
    out=[]
    for f in names:
        loc=source(m,f)
        if not loc:continue
        h,lines,nodes=loc
        hits=[]
        for token in terms:
            hits=[i for i,l in enumerate(lines,1) if token.lower() in l.lower() and not l.strip().startswith('#')]
            if hits:break
        methods=[n for n in nodes if n.name==fn] or [n for n in nodes if fn.lower() in n.name.lower()]
        match=next((n for n in methods if any(n.lineno<=i<=n.end_lineno for i in hits)),None)
        if not match:match=next((n for n in nodes if any(n.lineno<=i<=n.end_lineno for i in hits)),None)
        if not hits and not methods:continue
        if not match and methods:match=methods[0]
        out.append(dict(file=f,sha256=h,lines=hits[:4],token=token if hits else None,
                  entry=match.name if match else None,entry_line=getattr(match,'lineno',None),
                  signature=ast.unparse(match.args) if match else None))
        if len(out)>=limit:break
    return out

def audit_files(m,i):
    q=m=='q4'
    b=A+'models/'+('qwen4_exp' if q else 'deepseek_'+m)+'/'
    add=[]
    if i in (1,5,6,22):add+=[A+'ops/rotary_embedding.py',b+'model.py']
    if i in MOE:add+=[A+'ascend_forward_context.py',A+'ops/fused_moe/moe_comm_method.py',A+'ops/fused_moe/token_dispatcher.py']
    if i in ATT:
        add+=[b+'gbsa.py',A+'ops/gbsa.py',b+'qsa.py'] if q else [A+'attention/'+('dsa_v41.py' if m=='v41' else 'dsa_v1.py'),b+'indexer.py']
    if i in QMM|{4}:add+=[A+'quantization/methods/w8a8/w8a8_dynamic.py',A+'ops/linear.py']
    if i in (18,30):add+=[A+'ops/layernorm.py',A+'device/device_op.py']
    if i in (16,17,32):
        add+=([A+'ops/conv.py',b+'model.py'] if q else [
            'vllm/models/deepseek_v41/common/mm_preprocess.py' if m=='v41' else b+'mm_preprocess.py',b+'vision.py'])
    if i==8:add+=[A+'worker/v2/pcp_manager.py',A+'attention/context_parallel/common_cp.py',A+'attention/context_parallel/dsa_cp.py']
    if i==24:add+=[A+('ops/triton/sample/categorical_sample.py' if q else 'sample/sampler.py')]
    if i in (25,38):add+=['vllm/distributed/parallel_state.py',A+'distributed/parallel_state.py']
    if i in (29,36):add+=[A+'device/device_config.py']
    return list(dict.fromkeys(add+paths(m,i)+[A+'device/hardware_profile.py']))

def branch(m,i):
    if i in MOE:
        return '检查专家并行、MegaMoE、MC2 或 AllGather/AllToAll 的实际选择。核实共享专家、分发与合并的行归属'
    if i==8:return 'PCP 需独立成组。TP2 加 PCP2 至少四个 Worker，核对有效行和 padding 逆映射'
    if i in (18,30):return '核对残差融合、实际 RMSNorm 分派与返回元组。0.30 与 0.32 分开核对'
    if i in (16,17,32):return '启用视觉输入并验证图块与 padding。'+('核实 Conv3d.forward_oot' if m=='q4' else '核实实际 PatchEmbed 投影，禁止由未见卷积推断不适用')
    if i in ATT:return ('QSA、GBSA、GDN 或缓存复用' if m=='q4' else 'MLA、SWA、压缩比与 KV 复用')+'。核对缓存类型、页映射和消费者分派'
    if i in QMM:return '读取实际量化方法、分片、NZ 格式、scale 与动态量化调用。内部融合无可撤销入口时只读'
    if i in (12,19,39):return '按真实词表半开区间和并行汇聚检查，不能从全局 rank 猜分片'
    if i in (38,25):return '核对实际 TP 通信组、顺序、HCCL ABI 和完整参与集合，禁止只试单 rank'
    if i==24:return 'Qwen4 V2 比较累计质量阈值，无指数除法' if m=='q4' else '确认非贪心采样及指数噪声实际读者'
    return '核对部署配置与实例适用范围，无独立在线写入口'
def hardware(m):
    f=A+'device/hardware_profile.py'
    h,lines,_=source(m,f)
    result={}
    for k in ('A2','A3'):
        start=next(n for n,l in enumerate(lines) if f'AscendDeviceType.{k}: HardwareProfile(' in l)
        end=next(n for n in range(start+1,len(lines)) if lines[n].strip()=='),' and len(lines[n])-len(lines[n].lstrip())==len(lines[start])-len(lines[start].lstrip()))
        chunk=lines[start:end+1]
        compare=[]
        if any('_A3_CAPABILITIES' in x for x in chunk):
            i=next(i for i,l in enumerate(lines) if l.startswith('_A3_CAPABILITIES ='))
            j=next(j for j in range(i,len(lines)) if lines[j]=='}')
            compare=lines[i:j+1]
        result[k]=dict(start=start+1,end=end+1,
            flags=sorted({l.strip().split('.')[-1].strip(',') for l in chunk+compare if 'HardwareCapability.' in l}),
            policy=[x.strip() for x in chunk if 'moe_comm' in x.lower()])
    return dict(file=f,sha256=h,targets=result)

def aux(m,i):
    if i in QMM:return ['npu_dynamic_quant','npu_quant_matmul']
    if i in MOE:return ['npu_swiglu','npu_moe_gating_top_k','npu_moe_distribute_dispatch_v2','npu_moe_distribute_combine_v2']
    if i in (18,30):return ['npu_rms_norm','npu_add_rms_norm']
    if i in (6,22):return ['npu_rotary_mul','npu_apply_rotary_pos_emb']
    if i in ATT:return ['npu_fused_infer_attention_score','npu_mla_prolog_v2','npu_scatter_nd_update_']
    return []

def build(m,k):
    p=FIELD/(m+'-field18-'+k+'.zip')
    data=p.read_bytes()
    bundle=read_zip(data)
    check=m+'-nodevice-'+k+'.json'
    gate=read(O/'review18'/check)
    assert gate['zip_sha256']==sha(data) and gate['status']=='PASSED' and gate['devices_used'] is False
    q=m=='q4'
    blue=m if q else 'b'+m[1:]
    doc=read(O/('active41-'+m+'.json')) if m!='v4' else None
    spec=json.loads(bundle[('' if q else 'increment/')+'manifest18.json'])
    assert set(spec)==set(gate['rows'])
    signature=source(m,A+'models/__init__.py')
    alias={'q4':'Qwen4MoeForConditionalGeneration','v4':'DeepseekV4ForConditionalGeneration','v41':'DeepseekV41ForCausalLM'}[m]
    line=next(n for n,l in enumerate(signature[1],1) if alias in l)
    registry=dict(file=A+'models/__init__.py',line=line,sha256=signature[0],architecture=alias,
                  reference=signature[1][line-1:line+1])
    evidence={}
    for i,(obj,reader,fn,token) in R.items():
        if q and i==24:fn,token='_categorical_sample_main','threshold'
        if q and i==23:token='lm_head'
        if q and i==33:fn,token='generic_block_sparse_attention','sparse_block_idx'
        if i==38:fn='all_reduce'
        if q and i in (16,17,32):fn,token='forward_oot','_forward_conv'
        if q and i==17:obj,reader='卷积前左上补零','真实图块 Conv3d 和后续加法'
        if not q and i==17:fn,token='preprocess','ImageOps.'
        if not q and i==10:obj,reader='整数未重新编码，尺度传递错误','indexer QMM'
        files=audit_files(m,i)
        inventory={}
        for f in files:
            target=source(m,f)
            old=source(blue,f)
            if not target:continue
            inventory[f]=dict(sha256=target[0],reference=old[0] if old else None,
                              same_file=bool(old and old[0]==target[0]))
        refs=locate(m,files,[token],fn)
        s=spec.get(str(i))
        if s:
            assert s['version']==sha(pack(s['implementation']))
            assert all(inventory[n]['sha256']==a for n,a in s['files'].items())
        different=[k for k,v in inventory.items() if not v['same_file']]
        live=doc['rows'][i-1] if doc else None
        case=s['implementation']['spec'] if s else {}
        route=case.get('profile') or case.get('adapter')
        if s:
            if q:
                pre='profiles/'+route+'/'
                controls=[pre+'q4_driver17.py',pre+'series.py',pre+'qkv17.py']
                restore='close 拆钩、快照复原、audit 空闲、独立 health 请求'
            else:
                pre='increment/'
                controls=[pre+'run17.py',pre+'increment_worker.py',pre+'rules17.py']
                restore='disarm、clean、verify、恢复请求和 health'
            if i in (2,12,21):restore+='。写入 rank 按快照字节核对'
            if i==38 and q:restore+='。Native disarm、发送副本释放和状态归零'
            assert all(t in bundle for t in controls)
            adapters={}
            for filename in s['implementation']['adapters']:
                n=pre+filename+'.py'
                assert n in bundle
                adapters[n]=sha(bundle[n])
        else:
            controls=[]
            adapters={}
            restore='未提供写入，发现后保持只读'
        evidence[i]=dict(row=i,profile=route,scope='待现场验证' if s else '未入包',object=obj,
             blue_actual=(live['calculation'] if live else None),reader=reader,registration=registry,site_rule=s['site'] if s else None,
             selection=case.get('rule'),references=refs,files=inventory,source_differences=different,
             dispatch=branch(m,i),adapter_hashes=adapters,entry=controls,
             related_schemas={n:gate['op_schemas'][n] for n in aux(m,i)},schema_scope='仅核对注册，实际调用以现场追踪为准',
             native=('Native shim + HcclAllReduce' if q else 'TP 入口，非原生拦截') if i==38 else '无本行额外动态库',
             restore=restore,blue_result=live['calculation']['receipt'] if live else None,
             why_closed=None if s else ((live['gap'] or live['next']) if live else NEXT[i]),
             version=s['version'] if s else None,provisional=bool(s and s['provisional']),
             target_verified=False)
    return dict(model=m,image=gate['image_id'],blue=blue,archive_manifest_sha256=sha((dirs[m]/'manifest.json').read_bytes()),
        hardware=hardware(m),gate=check,zip_sha256=sha(data),device_trial=False,qualification_granted=False,rows=evidence)

def render(doc):
    lines=[]
    for name,d in doc.items():
        title={'q4':'Qwen4 开发镜像，A2 基准','v41':'V4.1 官方 0.32rc1 A3','v4':'V4 官方 0.30 A3'}[name]
        rows=d['rows']
        lines+=['## '+title,'','镜像 `'+d['image']+'`。共 41 行，'+str(sum(bool(t['profile']) for t in rows.values()))+' 行提供验证入口。见[安装及签名原件]('+d['gate']+')。','']
        hw=d['hardware']['targets']
        for key,flag in [('A2',hw['A2']),('A3',hw['A3'])]:
            lines.append('- '+key+' 在 hardware_profile.py 第 '+str(flag['start'])+'–'+str(flag['end'])+' 行。'+('相关能力标志包括 '+cap+'。' if (cap:=', '.join(c for c in flag['flags'] if any(n in c for n in ('RMS','MEGAMOE','MC2','FIA')))) else '该声明未列出相关能力标志，仍需核对实际分派。'))
        lines+=['','|行|入口|目标与调用线索|实际读者或待查条件|目标差异与现场确认|','|---|---|---|---|---|']
        for i,x in rows.items():
            entry=(x['profile']+('，暂定' if x['provisional'] else '')) if x['profile'] else '仅发现'
            loc=next((r for r in x['references'] if r['token']),None)
            ref=(' `'+Path(loc['file']).name+'#L'+str(loc['lines'][0])+'`') if loc else '，未见直接调用证据'
            diff='以 A2 为准，现场需核对' if name=='q4' else ('差异文件 '+str(len(x['source_differences'])) if x['source_differences'] else '已核文件同字节')
            lines.append('|'+str(i)+'|'+entry+'|'+x['object']+ref+'|'+(x['reader'] if x['profile'] else x['why_closed']).replace('|','/')+'|'+diff+'。'+x['dispatch']+'|')
        lines.append('')
    return lines

def main(keys):
    result={m:build(m,h) for m,h in keys.items()}
    dest=O/'review18'
    lines=['# 目标环境逐行核对','','**12 月 15 日更正**　下方 Qwen4 记录来自 A2 镜像。A3 专用镜像及分行执行限制见[独立核对单](../review19/README.md)。','',
        '每项比对镜像源码、注册入口与安装内容。表中行号是源码定位线索，只有 Worker 实际命中才能证明执行。硬件能力标志只表示可能的分派，不表示必然使用。','',
        '[完整记录](targets.json) 给出逐行适配器 SHA、依赖差异、Python 方法和相关算子签名、消费者及清理路径。镜像内只执行安装、导入、清单和动态库符号检查，未调用 A3 通信或推理。Qwen4 本页只对应 A2 构建。','',
        'MoE 逐组核对实际 EP 成员和分发方法。缓存先核对页归属、布局、生命周期和共享关系。跨硬件的新增融合路径先做零写入观察。已知接口消失时保留候选和错误，无安全恢复手段就停止该行。','']
    (dest/'targets.json').write_bytes(pack(result))
    (dest/'targets.md').write_bytes(('\n'.join(lines+render(result)).rstrip()+'\n').encode())
    for m,v in result.items():
        print(m,len(v['rows']),sum(bool(r['profile']) for r in v['rows'].values()),[i for i,r in v['rows'].items() if not r['references']])
if __name__=='__main__':
    import sys
    assert len(sys.argv)==4
    main(dict(zip(('q4','v41','v4'),sys.argv[1:])))
