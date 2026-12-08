"""One-time reviewed documentation edit, not a candidate/runtime configuration."""
import ast
import hashlib
import json
import zipfile
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs/v1.1-20261206/entry-audit-20261207'
SOURCE = ROOT / '.codex-tmp/contracts-candidates/ca63/extracted/source'
MANIFEST = ROOT / '.codex-tmp/contracts-candidates/ca63/source-manifest.json'
SHA = '5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c'
assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == SHA
manifest = json.loads(MANIFEST.read_bytes())
for name, digest in manifest.items():
    assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() == digest, name

# Scope means direct objects affected while enabled; downstream answer changes
# are assessed separately. Read-only/control contracts do not themselves inject.
# id|dimensions|write phase|consume phase|recovery phase|scope|specific explanation
ROWS = '''
C01|model_structure,runtime_source,exec_mode|module_return|prefill,decode|clean_remove_owned_hooks|tensor,layer,request,rank|替换真实模块返回；视觉分支只在图像前向执行，文本分支按实际有效行。
C02|runtime_source,torch_npu_schema,exec_mode|none_readonly|prefill,decode,sampling|frame_end_and_clean|tensor,operator,request,rank|只读 producer/copy/数值 consumer 关联，不注入；实际分支由数据流决定。
C03|model_structure,runtime_source,torch_npu_schema,exec_mode|none_readonly|prefill,decode|clean_remove_owned_hooks|tensor,operator,layer,request,rank|只在真实 GDN 不透明消费者上补消费证据；未经过不形成依赖。
C04|model_structure,quant_scheme,runtime_source,topology,exec_mode|quant_apply_arguments|prefill,decode|clean_remove_owned_hooks|tensor,operator,layer,request,rank|量化 apply 的真实输入和本地行列切分；只作用当前调用私有参数。
C05|quant_scheme,runtime_source,torch_npu_schema,topology,exec_mode|between_dynamic_quant_and_qmm|prefill,decode|call_return_and_clean|tensor,operator,layer,request,batch,rank|替换真实 DQ/QMM 之间的私有量化结果；B8 变体按同一实际批次共享尺度。
C06|model_structure,quant_scheme,runtime_source,torch_npu_schema,exec_mode|prepared_producer_consumer_boundary|prefill,decode|frame_end_and_clean|tensor,operator,layer,request,rank|仅已支持 Prepared 分支的真实生产/一次消费；未观测分支不声明可用。
C07|quant_scheme,runtime_source,torch_npu_schema|qmm_return|prefill,decode|call_return_and_clean|tensor,operator,layer,request,rank|替换真实 QMM 返回，原始权重不被持久改写。
C08|model_structure,quant_scheme,runtime_source,torch_npu_schema,topology,exec_mode|lm_head_matmul_return|prefill,decode|call_return_and_clean|tensor,operator,request,rank|本地 LM-head 分片上的矩阵乘返回；词表归属依实际 shard 证据。
C09|model_structure,runtime_source,torch_npu_schema,topology,exec_mode|compute_logits_return|sampling|sampling_end_and_clean|tensor,request,rank|汇总词表 logits 的私有替换，须关联到同一请求的真实 sampler。
C10|model_structure,runtime_source,torch_npu_schema,exec_mode|conv3d_arguments_or_return|vision_prefill|call_return_and_clean|tensor,operator,layer,request,rank|真实视觉塔 Conv3d/forward_oot；图像 patch 几何和私有操作数，不是文本实例。
C11|model_structure,runtime_source,torch_npu_schema,exec_mode|natural_view_write_boundary|prefill,decode|call_return_and_clean|tensor,operator,layer,request,rank|仅天然 base/view 写入链；本轮阻塞，没有合格 live 位置可登记。
C12|model_structure,runtime_source,torch_npu_schema,topology,exec_mode|fia_return|fresh_prefill|call_return_and_clean|tensor,operator,layer,request,rank|fresh TND prefill、无 block_table 的 FIA 最后一行；decode 不注入分母代理。
C13|model_structure,runtime_source,torch_npu_schema,exec_mode|fused_rope_arguments|prefill,decode|call_return_and_clean|tensor,operator,layer,request,rank|在真实融合 QKV/RoPE 调用使用私有 cos/sin 参数；不修改全局 cache。
C14|model_structure,runtime_source,torch_npu_schema,topology,exec_mode|mla_rotary_arguments|prefill,decode|call_return_and_clean|tensor,operator,layer,request,rank|MLA 专用分支；Qwen 当前未观测，不虚构已绑定位置。
C15|model_structure,runtime_source,torch_npu_schema|none_readonly_reference|prefill,decode|writer_consumes_reference_then_clean|tensor,operator,layer,request,rank|只读重算 pre-RoPE 参考，不重放业务写入；实际故障写入仍在 C16。
C16|model_structure,quant_scheme,runtime_source,torch_npu_schema,topology,exec_mode|kv_writer_arguments_before_real_cache_write|prefill,decode|actual_before_page_free_C20|tensor,layer,request,rank|替换实际 KV writer 输入并保存请求拥有槽；不是 startup 注入，也不是任意 cache 改写。
C17|model_structure,runtime_source,topology,exec_mode|none_control|prefill,decode|actual_before_page_free_C20|request,rank,service|提供请求/有效行/slot/page/代际关联；不自行注入；依赖 Engine 所有权事实。
C18|model_structure,runtime_source,torch_npu_schema,topology,exec_mode|none_readonly|prefill,decode|actual_before_page_free_C20|tensor,operator,layer,request,rank|只证明 FIA 实际读取有归属的 KV；不把无 cache prefill 当作 cache 消费。
C19|model_structure,runtime_source,torch_npu_schema,topology,exec_mode|none_readonly|prefill,decode|actual_before_page_free_C20|tensor,operator,layer,request,rank|证明真实 paged-attention cache 读取；具体是否出现以分支原件为准。
C20|runtime_source,topology,exec_mode|none_control|after_last_reader_before_free|drain_restore_verify_then_real_free|request,rank,service|页释放前恢复与分配器复用边界；最后一个算子返回不能替代 free。
C21|model_structure,runtime_source,torch_npu_schema,topology,exec_mode|after_real_kv_writer|prefill,decode|actual_before_page_free_C20|tensor,layer,request,rank|同请求范围内错槽；两项本轮阻塞，不作为可开启位置。
C22|runtime_source,torch_npu_schema,exec_mode|sampling_division_operand|sampling|call_return_and_clean|tensor,operator,request,rank|真实随机噪声 division 消费私有替换；不改业务随机数状态。
C23|runtime_source,topology|none_control|control,prefill,decode|control_boundary_audit|rank,tp_group,service|实际 TP/EP/CP 语义与成员核对；不靠张量尺寸推断组。
C24|runtime_source,torch_npu_schema,topology,exec_mode|before_real_all_reduce|prefill,decode|call_return_and_clean|tensor,operator,batch,rank,tp_group|每个 rank 私有发送缓冲区，在相同 collective 序号消费；调用方 buffer 不被覆盖。
C25|runtime_source,torch_npu_schema,cann_acl,native_abi,hardware,topology,exec_mode|native_arm_before_hccl_call|prefill,decode|native_disarm_after_call|tensor,operator,batch,rank,tp_group|实际 HcclAllReduce 的私有发送副本，依赖预加载库、真实 stream/communicator 和 ABI。
C26|native_abi,cann_acl,hardware|native_owned_region_submit|prefill,decode|C27_consumed_restore_release|tensor,operator,rank|只允许有 owner/generation 的真实 NPU 区域；资源预算和真实内存布局需核对。
C27|native_abi,cann_acl,hardware|none_recovery|after_real_consumer|native_restore_verify_release|tensor,operator,rank|共享恢复 ABI，必须先证明真实消费，不能覆盖合法原地输出。
C28|model_structure,quant_scheme,runtime_source,torch_npu_schema,native_abi|before_real_qmm_same_storage|prefill,decode|after_qmm_consumption_before_return|tensor,operator,layer,request,rank|第20行真实 QMM 同 storage 临时输入覆盖；共享 ABI 不改。
C29|model_structure,runtime_source,torch_npu_schema,topology,exec_mode|none_readonly|prefill,decode|same_step_residual_consumption|tensor,operator,layer,request,rank|记录同一步同一层 FIA 的全部有效 token 行，供 C30 使用。
C30|model_structure,runtime_source,torch_npu_schema,native_abi,cann_acl|before_real_residual_norm|prefill,decode|after_norm_consumption_before_return|tensor,operator,layer,request,rank|第26行完整连续 residual 区域临时写入，前3072列来自 FIA、其余列不变；超预算写前整次拒绝。
C31|model_structure,quant_scheme,runtime_source,torch_npu_schema,native_abi,cann_acl,topology,exec_mode|after_kv_writer_before_fia_read|decode|after_fia_consumption_before_return|tensor,operator,layer,request,rank|第41行只在实际 decode 新 V 槽尾部短租约；C20仍是页生命周期依赖。
C32|model_structure,quant_scheme,runtime_source,torch_npu_schema,cann_acl,hardware|paused_between_steps_enable|prefill,decode|standard_clean_before_resume|tensor,layer,rank|开启至 clean 期间，被改 rank 的共享权重影响所有经过目标矩阵的请求，不按注入请求隔离。
C33|model_structure,quant_scheme,runtime_source,torch_npu_schema,topology|paused_between_steps_enable|prefill,decode|standard_clean_before_resume|tensor,layer,rank|ND scale 作用于目标共享矩阵；词表写入由实际全局 token→local shard 决定，非归属 rank 零写入须有证明。
C34|cann_acl,native_abi,hardware|snapshot_before_parameter_write|prefill,decode|standard_clean_physical_byte_restore|tensor,rank|含 NZ padding 的物理存储快照与 ACL 恢复；普通逻辑 clone 不能替代。
C35|torch_npu_schema,cann_acl|snapshot_before_nd_region_write|prefill,decode|standard_clean_nd_byte_restore|tensor,rank|连续 ND 子区域恢复；只恢复自有区域，不覆盖父存储的其他合法字节。
C36|model_structure,runtime_source,topology,exec_mode|none_control|prefill,decode,sampling|step_end_and_clean|request,batch,rank,service|真实 execute/sample/logits 的边界、请求行与跨阶段关联，非算子出现次数推导。
C37|model_structure,runtime_source,topology,exec_mode|none_control|control,prefill,decode,sampling|clean_owned_bindings_only|rank,tp_group,service|当前实例、函数对象、安装身份、owner/代际/boot 和本宿主 pause/resume；不恢复别人的暂停。
C38|runtime_source,torch_npu_schema,cann_acl,native_abi,topology,exec_mode|none_control|control_after_drain|fence_clean_restore_audit|rank,tp_group,service|统一关闭协议；按实际持久/Native 路径清理，缺恢复证明进入隔离而非返回成功。
'''.strip()


def find_symbol(path, symbol):
    if symbol is None:
        return 1, len(path.read_text(encoding='utf-8').splitlines())
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    def visit(node, prefix=''):
        for child in getattr(node, 'body', []):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = (prefix+'.' if prefix else '') + child.name
                if name == symbol:
                    return child.lineno, child.end_lineno
                found = visit(child, name)
                if found:
                    return found
    result = visit(tree)
    if not result:
        raise ValueError('SOURCE_SYMBOL_MISSING:'+str(path)+':'+symbol)
    return result


catalog = json.loads((DOCS/'entry-contract-catalog.json').read_bytes())
original_layers = {c['id']:c['fixed_layer'] for c in catalog['contracts']}
refs = catalog['source_references']
base_wheels = {
    'demoncatpfi-0.4.0rc8-py3-none-any.whl':'bd501c769f88b52910f0173efea769c3d2b714520f75c6cb08d6de66532000a8',
    'demoncat_worker_extension-0.3.0rc8-py3-none-any.whl':'dcc451f4bd0dd49522bfbe9566a178a5cc8ddd16cabc53a105d920a9ef7b79b0',
}
for key, row in refs.items():
    if row.get('repo') != 'product':
        continue
    path = SOURCE/row['path']
    if row['path'] not in manifest:
        row['candidate_verified'] = False
        member = row['path'].removeprefix('src/')
        for wheel, expected in base_wheels.items():
            archive=ROOT/'.codex-tmp/yellow86-ca63-base-wheels'/wheel
            assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
            with zipfile.ZipFile(archive) as package:
                if member not in package.namelist():continue
                data=package.read(member)
            local=ROOT/'.codex-tmp/base-wheel-reference-review'/member
            local.parent.mkdir(parents=True,exist_ok=True);local.write_bytes(data)
            start,end=find_symbol(local,row.get('symbol'))
            row.update(line=start,end_line=end,sha256=hashlib.sha256(data).hexdigest(),
                candidate='ca63',candidate_verified=True,evidence_origin='PINNED_BASE_WHEEL',
                wheel=wheel,wheel_sha256=expected,wheel_member=member,candidate_package_member=False)
            break
        # C++ source outside the package remains historical, never promoted
        # to evidence for the actual installed Native ELF.
        continue
    start, end = find_symbol(path, row.get('symbol'))
    row.update(line=start, end_line=end, sha256=manifest[row['path']], candidate='ca63', candidate_verified=True)

EXTRA = {
 'inventory':('capability_inventory.py','build_inventory'),
 'foundation_current':('foundation_binding.py','current'),
 'foundation_prepare':('foundation_binding.py','prepare'),
 'module_observer':('module_contracts.py','ModuleContracts'),
 'quant_join':('quant_contract_join.py','join_float_apply'),
 'kv_head':('kv_head_contract.py','local_heads'),
 'kv_backend':('kv_backend_contracts.py','KVBackendContracts'),
 'native_hccl_contract':('native_collective_contracts.py','private_probe'),
 'native_row26_contract':('native_row26_contracts.py','bind'),
 'parameter_probe':('parameter_storage_probe.py','private_roundtrip'),
}
for key,(file,symbol) in EXTRA.items():
    rel='fault_injection/b3/'+file;start,end=find_symbol(SOURCE/rel,symbol)
    refs[key]=dict(repo='product',path=rel,symbol=symbol,line=start,end_line=end,
        sha256=manifest[rel],candidate='ca63',candidate_verified=True)

dimension_basis = {
 'model_structure':('inventory','模块树、config 与实物尺寸/MRO；具体角色和实际函数对象仍逐项核对'),
 'quant_scheme':('inventory','实际量化类、INT8 权重、apply 绑定；不能仅凭模型名判断 W8A8'),
 'runtime_source':('stack','已审源码结构与调用边界；源码标注只是审查输入，非部署放行'),
 'torch_npu_schema':('consume','真实算子 schema/alias/copy 与消费；名称相同不代表语义相同'),
 'cann_acl':('physical','NPU 实物布局、设备同步或 ACL 拷贝路径；库/驱动证据须现场采集'),
 'native_abi':('native_regions','Native 区域 ABI、owner、租约、stream 和恢复返回；不能由版本号推导'),
 'hardware':('physical','实物 NPU 存储布局与设备内存；芯片变更需重新观测，不预置兼容声明'),
 'topology':('group','实际组成员和分片/帧语义；敏感机制不能由 TP 数字推导所有权'),
 'exec_mode':('foundation_prepare','真实模型执行/采样边界、eager 与启动配置；融合路径变化可能使入口不可见'),
}
specific = {
 'C01':['module_observer'], 'C04':['quant_guard'], 'C05':['quant_join'],
 'C16':['kv_backend','kv_head'], 'C17':['kv_backend'], 'C18':['kv_backend','kv_head'],
 'C19':['kv_backend','kv_head'], 'C23':['foundation_prepare'], 'C25':['native_hccl_contract'],
 'C30':['native_row26_contract'], 'C32':['parameter_probe'], 'C33':['parameter_probe'],
 'C34':['parameter_probe'], 'C35':['parameter_probe'], 'C36':['foundation_prepare'],
 'C37':['foundation_current'], 'C38':['foundation_current'],
}
by_id = {c['id']:c for c in catalog['contracts']}
for line in ROWS.splitlines():
    cid,dims,write,consume,recovery,scope,note=line.split('|')
    c=by_id[cid]; dims=dims.split(',')
    actual_refs=[k for k in c['source_refs']+specific.get(cid,[]) if refs[k].get('candidate_verified')]
    c['depends_on']=dims
    c['depends_on_evidence']={}
    for dimension in dims:
        generic_ref,reason=dimension_basis[dimension]
        # ABI for ACL physical snapshots is the real ctypes ACL interface,
        # rather than the unrelated postwrite lease ABI.
        if cid=='C34' and dimension=='native_abi':generic_ref='physical'
        if cid=='C25' and dimension in ('native_abi','cann_acl','hardware'):
            generic_ref='native_hccl_contract'
            reason='真实 HcclAllReduce 库身份、私有发送缓冲区与释放状态；以实际 Native HCCL 原件核对，不引用 postwrite ABI'
        if cid in ('C26','C27') and dimension in ('native_abi','cann_acl','hardware'):
            generic_ref='native_regions'
            reason='Native owned region 的真实设备内存、ABI 和 owner/lease 恢复；以安装库与调用结果核对'
        c['depends_on_evidence'][dimension]=dict(source_refs=list(dict.fromkeys(actual_refs+[generic_ref])),
            reason=reason, interpretation='REVIEW_SCOPE_NOT_COMPATIBILITY')
    c['lifecycle']=dict(write_phase=write,consume_phase=consume.split(','),recovery_phase=recovery,
        source_refs=actual_refs, startup_injection=False, executable_policy=False)
    c['impact_scope']=dict(levels=scope.split(','),while_enabled=note,scope_kind='DIRECT_OBJECT_OR_CONTROL_SCOPE',
        source_refs=actual_refs, downstream_effect='由故障推理及恢复原件单独核对')
    if 'discovery_provider' not in c:
        c['discovery_provider']=dict(source_refs=actual_refs, automatic_fallback=False,
            note='实物模块/算子/参数与已审分支联合定位；本文不增加任何定位或准入实现')
    if 'evidence_sources' not in c:
        c['evidence_sources']=[dict(path=refs[k]['path'],symbol=refs[k].get('symbol'),
            sha256=refs[k]['sha256']) for k in actual_refs]
assert len(ROWS.splitlines()) == len(by_id) == 38
for c in by_id.values():
    assert set(c['depends_on']) <= set(dimension_basis)
    for evidence in c['depends_on_evidence'].values():
        assert evidence['source_refs'] and all(refs[k].get('candidate_verified') for k in evidence['source_refs'])
assert {c['id']:c['fixed_layer'] for c in catalog['contracts']} == original_layers
catalog['historical_design_product_commit']=catalog['product_commit']
catalog['product_commit']='1aa0d59d5c585949a3f33d82b90e7861a00b3c19'
catalog['status']='DOCUMENTATION_REVIEWED_AGAINST_CA63_NOT_RUNTIME_CONFIGURATION'
catalog['updated_at']=datetime.now(timezone.utc).isoformat()
catalog['candidate_source_manifest_sha256']=SHA
catalog['annotation_policy']=dict(requests=['d6e0e5a9-1813-427e-963f-4a2f6cc14fd6','d77d02e6-e8ca-46f4-b6b7-cd0e0844d00c'],
    json_grants_admission=False,json_defines_semantics=False,json_defines_recovery=False,
    profiles_created=False, inheritance=False, source='ca63 static code plus separately linked A2 observations')
# Intentionally write a draft; apply only with the complete Stage4 review.
out=ROOT/'.codex-tmp/entry-contract-catalog-annotated-draft.json'
out.write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(status='DRAFT',contracts=38,frozen_candidate_files_verified=len(manifest),output=str(out))))
