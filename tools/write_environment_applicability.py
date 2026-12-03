"""49-row forecast, kept distinct from formal qualification and live evidence."""
import argparse
import hashlib
import json
from pathlib import Path


def dependency(name):
    if name.startswith(('external.row14_', 'external.row40_')):
        return '16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA'
    if name in ('41.tail_column','26.fia_destination','20.buffer_substitute'):
        return 'postwrite Native制品SHA、CANN/torch/torch_npu ABI和实际映射库身份；各自真实消费者'
    if name=='external.row38_hccl_int8':
        return 'HCCL量化Native制品SHA/ABI、实际TP组和两rank通信；16 token范围'
    if name=='external.row38_entry_int8':
        return 'all_reduce入口、TP组成员、实际shape和dtype；16 token范围'
    if name.startswith('18.'):
        return 'AscendGemmaRMSNorm / 融合RMSNorm输入输出契约、真实消费者和固定命名变体'
    if name=='external.row6_rope_clip4096':
        return '8K配置、真实4096位置阈值、旋转实现和后续Attention消费者'
    if name=='quant.batch_shared_scale':
        return 'W8A8 DynamicQuant/QMM、多请求同decode批次、B8部署和串行B1金丝雀'
    if name=='external.row24_exponential_noise':
        return '真实sampler及指数噪声站点、温度和seed；不保证logits变化'
    if name=='external.row12_lm_head_weight':
        return 'LM-head权重分片、目标词表rank、非目标rank零写入守卫、权重字节恢复'
    if name.startswith(('external.row2_', 'external.row21_')):
        return 'W8A8权重/scale和量化apply源码、物理存储、独占租约与派生缓存边界'
    if 'conv3d' in name or name.startswith(('17.', '20.operator_input_precision_transform')):
        return '真实视觉Conv3d路径、图片身份/grid、dtype与参数签名；文本不能证明视觉适用'
    if name in ('15.alias_detach','28.fia.query_partition_proxy'):
        return '真实Attention output写入/读取或合法query分区；ND代理身份不扩大为原硬件机理'
    if name=='22.wrong_row':
        return '融合mRoPE/旋转站点的实际输入输出与位置范围'
    return '既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫'


def write(authority, output):
    source=Path(authority).read_bytes();doc=json.loads(source)
    names=[r['l3']['mechanism'] for r in doc['records']]
    if len(names)!=49 or len(set(names))!=49:raise ValueError('EXACT_49_REFERENCE_MECHANISMS_REQUIRED')
    rows=[]
    native={'41.tail_column','26.fia_destination','20.buffer_substitute','external.row38_hccl_int8'}
    for row in doc['records']:
        name=row['l3']['mechanism']
        rows.append(dict(mechanism=name,reference_l3_sha256=row['l3']['registration_sha256'],
            reviewed_target_count=len(row['l3']['resolved_targets']),dependency=dependency(name),
            yellow_026='UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用',
            yellow_030=('NOT_APPLICABLE_WITH_EXISTING_NATIVE: 9.1库不能直接在9.2.1使用；新构建/ABI需独立审查'
                        if name in native else 'SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项'),
            a3_qualification_granted=False,forecast_only=True))
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    result=dict(schema='dcat.environment.applicability.forecast.v1',reference_authority_sha256=hashlib.sha256(source).hexdigest(),
        rows=rows,scope='Qwen3.8 W8A8 TP2; not V4, not a new registration',
        baseline='Yellow 910B3 / driver26.1.0 / firmware9.0.0.6.200; actual software and model SHAs must be observed',
        rule='No environment-wide refusal solely for a qualification mismatch; no automatic approval of unknown source or Native ABI')
    (out/'environment-applicability-49.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    lines=['# 49项：黄区0.26与0.30适用性预判','',
        '这是部署前预判，不是现场验收、正式资格或0.30兼容性声明。0.26使用现有已审查源码时可逐项检查；0.30没有足够的实际源码/签名证据，不把版本号相同或较高当作兼容证明。',
        '', '|精确机制|必须保留的技术边界|黄区0.26|黄区0.30 / CANN9.2.1|','|---|---|---|---|']
    lines += [f"|`{r['mechanism']}`|{r['dependency']}|{r['yellow_026']}|{r['yellow_030']}|" for r in rows]
    (out/'environment-applicability-49.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
    return dict(status='FORECAST_WRITTEN',rows=len(rows),qualification_granted=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--authority',required=True);p.add_argument('--output',required=True)
    print(json.dumps(write(**vars(p.parse_args()))))
