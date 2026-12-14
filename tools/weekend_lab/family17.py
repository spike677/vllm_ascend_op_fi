"""Read only pinned official configs and static Ascend sources. No model imports."""
from v4_1214 import ROOT,OUT,sha,pack,json
import re
ROOTS=ROOT/'.codex-tmp/ds14'
J=ROOTS/'v0.32.0rc1-2bb/vllm_ascend/models'
FILES={'GlmMoeDsaForCausalLM':['deepseek_mtp.py'],
'Glm5NextForConditionalGeneration':['glm5next/model.py','glm5next/kda.py'],
'KimiK3ForConditionalGeneration':['kimi_k3.py'],
'MiniMaxM3SparseForConditionalGeneration':['minimax_m3/minimax_m3.py','minimax_m3/minimax_m3_vl.py']}
def condition(i,t,vision,registered):
    if not registered:return '工具未适配','先核对上游原生注册、昇腾插件及运行时实例，禁止改名复用'
    if i==29:return '硬件分支不启用','310P 路径不计 A2 资格'
    if i in (16,17,32):
        return ('测试请求未触发','图片、视觉塔和真实消费者') if vision else ('工具未适配','公开配置无视觉字段，待核对实际制品与权重索引')
    if i==8:return '部署配置未启用','CP 分片及恢复，按原请求逐行对照'
    if i in (6,14,22,40):return '测试请求未触发',{6:'4095/4096/4097 分界',14:'实际 KV 写后读及旋转边界',22:'相同 Q 与错位 RoPE 对照',40:'跨页槽位与下游实际读'}[i]
    if i==10:return '测试请求未触发','B8、真实同批调度及消费'
    if i==24:return '测试请求未触发','随机采样、固定种子和除数来源'
    if i in (2,9,11,20,21,31,37):return '工具未适配','按投影核对实际量化描述、dtype、物理格式、载入和 QMM'
    if i in (3,7,13,23):return '工具未适配','区分稠密层、哈希和普通专家，核对选择、激活和共享路径'
    if i in (12,19):return '工具未适配','词表归属、真实矩阵乘和 TP 汇聚'
    if i in (26,28,33,38,39,41):return '工具未适配','实际硬件分支、ABI、通信组与算子边界'
    return '工具未适配','核对执行路径、消费和恢复'
def build():
    registry=(J/'__init__.py').read_text()
    sheet=json.loads((OUT/'matrix41.json').read_bytes())['rows']
    assert len(sheet)==41
    report={}
    md=['# 三家模型离线选型与启用条件','','按版本比较，Flash 与标准版并列核对。表内均为静态候选。缺少独立 Ascend 量化描述时，内嵌量化配置不能证明存在 W8A8 路径。未运行项不计零通过率。','','|型号与配置|架构|层数|组件|0.32rc1 插件注册|量化提示|','|---|---|---:|---|---|---|']
    for f in sorted((ROOTS/'catalog').glob('*/*/*/config.json')):
        org,name,rev,_=f.relative_to(ROOTS/'catalog').parts
        cfg=json.loads(f.read_bytes())
        t=cfg.get('text_config',cfg)
        arch=cfg['architectures'][0]
        url=f'https://huggingface.co/{org}/{name}/blob/{rev}/config.json'
        q=t.get('quantization_config') or cfg.get('quantization_config') or {}
        reg=('"'+arch+'"') in registry
        paths=FILES.get(arch,[])
        files={k:sha((J/k).read_bytes()) for k in ['__init__.py',*paths]}
        linear=t.get('linear_attn_config')
        sparse=t.get('sparse_attention_config')
        role='MSA' if sparse else ('KDA + MLA' if linear else 'MLA / DSA')
        verify={'MSA':'核对稀疏层和稠密层，超过 block_size × topk 后检查实际选块、padding 和消费者',
          'KDA + MLA':'按源码核对层序号基数、卷积及递归状态归属。前缀、解码和新请求分别验证状态读写与清零',
          'MLA / DSA':'越过 index_topk，检查共享或跳过索引的层，关联最终选块与实际 KV 读取'}[role]
        scope={}
        for row in sheet:
            i=row['row']
            state,reason=condition(i,t,'vision_config' in cfg,reg)
            if i in (1,4,5,25,27,35,36):state,reason='独立项',row['disposition']
            scope[i]=dict(fault=row['fault'],state=state,condition=reason,measured=False)
        assert name not in report
        report[name]=dict(url=url,config_sha256=sha(f.read_bytes()),architecture=arch,plugin_override=reg,
             files=files,role=role,condition=verify,layers=t['num_hidden_layers'],quantization=q,
             independent_quant_description=(f.parent/'quant_model_description.json').is_file(),
             flags={k:t[k] for k in ('linear_attn_config','sparse_attention_config','index_topk','layer_types','mlp_layer_types','first_k_dense_replace','num_nextn_predict_layers','n_routed_experts') if k in t},
             rows=scope,qualification_granted=False)
        md.append(f"|[{name}]({url})|{arch}|{t['num_hidden_layers']}|{role}|{'有' if reg else '未见同名覆盖'}|{q.get('quant_method','未声明')}|")
    md+=['','## 源码检查','','- GlmMoeDsa 在 deepseek_mtp.py:74 继承上游类。5.2/5.3 必须复核索引复用模式，5.1 不能直接证明。',
        '- GLM-5.3-Flash 在 glm5next/model.py:321 分派 KDA 与 MLA。标准版 5.3 使用另一架构。',
        '- kimi_k3.py:389/755 分别涉及 MLA 和混合模型。K3.1-Pro 的 KimiK31 注册需另证。',
        '- minimax_m3/minimax_m3.py:208/735/850 覆盖稀疏注意力、专家和注意力封装。两个配置均有 128-token 块和 top-16，超过 2048 后检查选择。','']
    for model,v in report.items():md.append('- '+model+'　'+v['condition'])
    md+=['','## 41 行静态矩阵','','各格为首个待核条件，详细原因和源码 SHA 在 [JSON](family17.json)。','', '|库行|故障|'+'|'.join(report)+'|','|---|---|'+'---|'*len(report)]
    for row in sheet:
        i=row['row']
        md.append(f"|{i}|{row['fault']}|"+'|'.join(v['rows'][i]['state'] for v in report.values())+'|')
    (OUT/'family17.json').write_bytes(pack(report))
    (OUT/'family17.md').write_bytes(('\n'.join(md)+'\n').encode())
    print(len(report),len(sheet))
if __name__=='__main__':build()
