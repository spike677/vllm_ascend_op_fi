"""Human descriptions for fixed B.3 recipes; no device imports or admission."""
import re


HANDLERS = {
    'offset_wraparound': ('有符号偏移回绕', '有限宽字节偏移溢出后读取合法的折返行'),
    'fp16_overflow': ('半精度乘加上溢', '有限 FP16 操作数实际乘加产生正无穷'),
    'paged_blocksize_tiling': ('分页解码切分', '核对同一历史两种原生注意力页宽的真实差异'),
    'fused_cast_boundary': ('乘加转换边界', '仅应用可复算的一个 BF16 ULP 的转换时机差异'),
    'query_shape_tiling': ('预填查询切分', '对同一可见前缀分段调用原生注意力'),
    'split_reduce': ('分立低精归约', '真实输入使用 BF16 分块均方和逆平方根'),
    'early_dequant': ('提前反量化', '将两路 INT8 操作数提前反量化为 BF16 再相乘'),
    'input_fp16_cast': ('未拦截的 FP16 窄化', '在选定线性层使用 FP16 操作数与乘积'),
    'expert_overflow': ('单专家超额贡献丢失', '保留其余路由的原始权重'),
    'router_round': ('路由分数量化', '改变非哈希选择器读取的门控分数'),
    'weight_requant': ('权重量化偏移', '改写量化权重值'),
    'expert_i4_code_offset': ('路由专家有符号 INT4 码偏移', '按独立半字节做饱和偏移'),
    'weight_sign': ('权重符号翻转', '翻转选中权重的符号位'),
    'mantissa0': ('激活精度降低', '截去 SwiGLU 输出的尾数位'),
    'position_clip': ('位置索引截断', '将超出阈值的位置索引截断'),
    'input_gain': ('投影输入衰减', '缩小投影算子的输入'),
    'zero': ('MLP 贡献丢失', '将 MLP 输出置零'),
    'previous_scale': ('主投影激活尺度错位', '主投影读取同请求上一位置的原始尺度，索引读取本次原尺度'),
    'saturation': ('量化饱和', '缩小量化尺度，使大值饱和'),
    'batch': ('批内尺度挤压', '批内共享量化尺度'),
    'scale_over': ('量化尺度偏大', '增大量化尺度，降低数值分辨率'),
    'requant': ('激活重量化', '改写激活量化结果'),
    'vocabulary_int8': ('词表映射坍塌', '放大量化步长，令选中词表行的编码重合'),
    'vocabulary_zero': ('词表权重坍塌', '将指定 token 对应的权重行置零'),
    'key_quant': ('Key 精度降低', '量化新写入的 Key'),
    'alias': ('别名写入丢失', '将写入转到私有副本，使原缓冲区保留旧值'),
    'compute_precision': ('视觉计算精度降低', '降低视觉卷积的计算精度'),
    'padding': ('视觉填充偏移', '改变视觉卷积的空间填充'),
    'gain256': ('输出放大', '放大选定模块的输出'),
    'patch_truncate_fp16': ('视觉卷积操作数降精度', '用截短尾数的临时操作数计算图像投影'),
    'patch_asymmetric': ('视觉卷积不对称补边', '改变普通卷积的输入边界，输出网格不变'),
    'patch_input_e4m3fn': ('图块输入 E4M3FN 转换', '只对图块输入往返转换，不改变权重'),
    'image_previous': ('同图前驱补丁替换', '使用当前图像或独立图块内部的相邻补丁'),
    'local_int8_sum': ('TP 求和前的本秩 INT8 量化往返', '原始输入保持不变，各秩使用私有 BF16 实参完成同步求和'),
    'first_key_mass': ('注意力分母重复计入首组键', '保留分子和缓存，仅对实际可见多组键的行重算，sink 只计一次'),
    'attention_residual': ('注意力值误入残差', '合并读取同一位置的私有残差，原注意力输出和原残差保持不变'),
    'full_k_cancellation': ('矩阵乘全 K 抵消', '在有限操作数下核对真实投影结果和读者，不改写返回值'),
    'output_inf': ('投影非有限值', '将当前有效投影的首列替换为正无穷'),
    'reverse_bf16': ('词表投影逆序累加', '将同一组 BF16 部分积逆序累加后送入词表汇聚'),
    'accumulation_precision': ('累加精度降低', '降低词表投影的累加精度'),
    'input_buffer_swap': ('输入缓冲区替换', '替换量化矩阵乘实际读取的输入'),
    'operand_quant': ('视觉操作数量化', '量化视觉卷积的操作数'),
    'weight_scale': ('权重尺度损坏', '改写量化权重的尺度'),
    'position_row_swap': ('位置行错位', '替换旋转位置编码使用的索引行'),
    'inf_last': ('投影非有限值', '将末个有效 token 的投影输出写为正无穷'),
    'repeat_counter': ('分类采样计数器重复', '固定分类采样的随机位置，保留业务序列位置'),
    'exponential_noise': ('指数采样噪声偏差', '放大采样除法读取的部分指数噪声'),
    'noise_bias': ('采样噪声偏置', '改变采样器使用的指数噪声'),
    'attention_destination': ('注意力目标缓冲区错误', '改写注意力输出的目标缓冲区'),
    'denominator64': ('注意力输出衰减', '缩小注意力后端输出'),
    'gain_eighth': ('归一化方差偏大', '缩小归一化输出'),
    'gain8': ('归一化方差偏小', '放大归一化输出'),
    'scale_transfer': ('量化尺度传递错误', '改变传给量化消费者的尺度'),
    'requant_output': ('重量化路径错误', '改变量化结果的重量化路径'),
    'input_quant': ('视觉输入量化', '量化视觉卷积的输入'),
    'floor': ('舍入偏置', '对量化值使用向下舍入'),
    'communication_quant': ('通信精度降低', '量化真实通信操作读取的发送缓冲区'),
    'accumulation_range': ('累加范围受限', '限制量化矩阵乘的累加范围'),
    'misdirect': ('KV 写入错位', '将新 Key 写入其他受控槽位'),
    'kv_tail': ('KV 尾部损坏', '将新 Value 的尾部元素置零'),
    'operand_cast': ('视觉操作数转换', '降低视觉卷积操作数的数据精度'),
}

SCOPES = {
    'attention.output_projection': '全注意力输出投影',
    'decoder.swiglu_output': 'SwiGLU 输出',
    'attention.rope': '旋转位置编码调用点',
    'decoder.dynamic_quant_projection': '动态量化投影',
    'decoder.mlp_output': 'MLP 输出',
    'decoder.lm_head': '词表投影',
    'attention.new_key_all_layers': '全注意力缓存',
    'attention.full_attention_backend': '全注意力后端',
    'vision.patch_conv3d': '视觉 Conv3d',
    'decoder.input_and_post_attention_norm': '注意力前后归一化',
    'decoder.native_residual_projection': '残差输入投影',
    'decoder.final_mlp_output_projection.last_valid_token': '末层 MLP 输出投影',
    'sampler.exponential_noise': '采样器',
    'tp.collective_buffers': 'TP 通信缓冲区',
    'decoder.local_column_projection': '本地列切分投影',
    'decoder.generic_activation': '归一化与 SwiGLU 激活',
    'decoder.logits': 'logits',
}

GENERIC_TARGETS = {'weight': '权重', 'activation': '激活', 'kv': 'Key', 'logits': 'logits'}
GENERIC_MODES = {
    'bitflip_sign': ('符号位翻转', '翻转选中值的符号位'),
    'bitflip_exponent': ('指数位翻转', '翻转选中值的最高指数位'),
    'zero': ('置零', '将作用范围内的值置零'),
    'nan': ('NaN', '将选中值写为 NaN'),
    'inf': ('正无穷', '将选中值写为正无穷'),
    'random': ('随机值', '使用独立且可重现的随机值替换'),
    'precision': ('精度降低', '降低作用范围内数值的精度'),
}


def sampling_help(names, argv):
    """Describe only the sampler commands exposed by the selected entry."""
    if not names or not any(arg in ('-h','--help') for arg in argv):
        return None
    from .b3_public_names import SAMPLING_COMPAT, command_catalogue
    catalogue=command_catalogue(names)
    alias=catalogue.get(SAMPLING_COMPAT,{}).get('alias_of')
    if not alias:
        return None
    choices='、'.join(f"{name} ({item['sampling']['semantic_version']})"
                     for name,item in catalogue.items() if 'sampling' in item and 'alias_of' not in item)
    return (f'第 24 行可选 {choices}。请按实例的采样路径显式选择。'
            f'旧名 {SAMPLING_COMPAT} 仅按 {alias} 开启，查询与清理沿用已有绑定。')


def variant_label(rows):
    """Display only the identity supplied consistently by the service."""
    recipes = [r.get('recipe') or {} for r in rows]
    if not any('primitive_id' in r for r in recipes):
        return ''
    signatures = [(r.get('name'),r.get('primitive_id'),r.get('semantic_version'),
                   r.get('mode')) for r in recipes]
    first = signatures[0]
    if not all(s == first for s in signatures):
        return None
    if not all(isinstance(x,str) and x for x in first):
        return '原语版本待实例确认'
    return first[1]+'@'+first[2]


def description(definition):
    if definition.get('alternatives') and not definition.get('primitive_id'):
        return '待实例确认',definition['relation']
    if 'semantic_version' in definition:
        if definition.get('title'):
            return f"#{definition['row']} {definition['title']}", definition['relation']
        return HANDLERS[definition['handler']][0], definition['relation']
    if definition['handler'] == 'generic':
        _, target, mode = definition['name'].split('.')
        title, effect = GENERIC_MODES[mode]
        return GENERIC_TARGETS[target] + title, effect
    title, effect = HANDLERS[definition['handler']]
    if definition['handler'] == 'key_quant':
        fmt = '整数' if definition['format'] == 'integer' else '浮点'
        granularity = '按 token' if definition['granularity'] == 'token' else '按 head'
        source = '旋转前尺度' if definition['scale_source'] == 'pre' else '旋转后尺度'
        return f'Key {fmt}量化', f'{granularity}量化新 Key，使用{source}'
    return title, effect


def bound_locations(selected, rank):
    """Expand only submitted evidence, never run discovery or change a filter.

    An engine can expose many logical modules under one site. A scope pattern
    alone is insufficient to give a count, as is a list of projected shapes.
    """
    from fnmatch import fnmatchcase
    site = selected.get('site')
    if not site:
        return []
    if not re.search(r'[*?\[]',site):
        return [dict(name=site)]
    row = selected.get('discovery',{}).get(str(rank),{})
    if type(rank) is not int or type(row.get('rank')) is not int or row['rank'] != rank or row.get('site') != site:
        return []
    dispatch = row.get('dispatch',{})
    paths = []
    if dispatch.get('paths'):
        if type(dispatch['paths']) not in (tuple,list):
            return []
        paths.extend(dispatch['paths'])
    elif type(dispatch.get('readers')) in (tuple,list):
        for reader in dispatch['readers']:
            if not isinstance(reader,dict):
                return []
            if 'qkv' in reader:
                fields = ('qkv','index')
            elif 'weight' in reader and type(reader.get('is_index_source')) is bool:
                fields = ('weight','index_weight') if reader['is_index_source'] else ('weight',)
                if not reader['is_index_source'] and reader.get('index_weight') is not None:
                    return []
            elif dispatch.get('reader_kind') == 'shared_a8_tp':
                fields = ('gate','down')
            else:
                return []
            paths.extend(reader.get(f) for f in fields)
    # The local grouped adapter stores a selector anchored at the layer
    # prefix. Its '*.' consumes the prefix in the original filter, not
    # another layer in the resolved module path. A persistent site also
    # names the exact field within that module.
    if dispatch.get('adapter') == 'w4a8_grouped.4':
        selector = dispatch.get('filter')
        if type(selector) is not dict or type(selector.get('module_glob')) is not str:
            return []
        pattern = selector['module_glob']
        if not site.endswith('.'+pattern):
            return []
        match = re.fullmatch(r'\*\.(\d+\.mlp\.experts\.routed_experts)(\.w13_weight_scale)?',pattern)
        if match:
            prefix = site[:-len(pattern)]
            if (not prefix.endswith('layers.') or paths != [prefix+match[1]]
                    or 'layer_axis' in dispatch):
                return []
            if match[2]:
                if (dispatch.get('reader_kind') != 'w13_channel_pair'
                        or dispatch.get('unit') != 'persistent_scale'
                        or dispatch.get('field') != match[2][1:]):
                    return []
                paths = [paths[0]+match[2]]
            elif 'field' in dispatch or dispatch.get('unit') == 'persistent_scale':
                return []
            site = prefix+pattern[2:]
        elif pattern != '*.mlp.experts.routed_experts' or 'field' in dispatch:
            return []
    if not paths or any(type(p) is not str or not p or re.search(r'[*?\[]',p)
                        or not fnmatchcase(p,site) for p in paths):
        return []
    if len(set(paths)) != len(paths):
        return []
    if 'bound_paths' in selected and tuple(paths) != tuple(selected['bound_paths']):
        return []
    return [dict(name=p) for p in paths]


def service_query(name, result):
    """Report Worker-local counters separately from completed HTTP responses."""
    rows = result['ranks']
    owners = {r['value'].get('owner') for r in rows}
    if len(owners)!=1 or None in owners:
        return [name+' · 状态不一致，请核对各 rank 回执']
    requests = {r['value'].get('request_count') for r in rows}
    count = next(iter(requests)) if len(requests)==1 else None
    # In older dedicated records the generic controller counter was always
    # zero. Only the single API gate can account for delivered responses.
    if (any(x.get('plugin') is False for x in result.get('identity',())) and
            not all(r['value'].get('request_count_source')=='api_completed_since_enable' for r in rows)):
        count = None
    completed = str(count) if type(count) is int and count>=0 else '未记录'
    identity = variant_label([r['value'] for r in rows])
    if identity is None:
        return [name+' · 各秩原语或版本不一致，请核对原件']
    lines = [name+' · 已开启'+(' · '+identity if identity else ''),'本次开启后已完成请求 '+completed]
    for row in rows:
        value = row['value']
        report = value.get('report',{})
        attempts = report.get('attempts',{})
        def number(n):
            return str(n) if type(n) is int and n>=0 else '未记录'
        # The status producer already accounts for rejected events. Do not
        # count them a second time or claim consumption from the hit count.
        targets = value.get('targets',[])
        fails = [t.get('failed') for t in targets]
        failed = sum(fails) if fails and all(type(v) is int and v>=0 for v in fails) else None
        hit='命中 '+number(attempts.get('hits'))
        if report.get('hits_lower_bound'):
            hit=('命中至少 '+number(attempts.get('hits')) if report.get('retained_steps')
                 else '未采样命中步数')
            if report.get('changed_operand_read') is True:
                hit+='（已消费改动槽）'
        detail=''
        if 'retained_steps' in report:
            detail='，保留明细 '+number(report['retained_steps'])+' 步'
        if 'completed_steps' in report:
            detail='，完成 '+number(report['completed_steps'])+' 步'+detail
        lines.append('rank '+number(row.get('rank'))+'  调度帧 '+number(report.get('steps'))+
                     detail+'，'+hit+'，消费 '+number(attempts.get('consumed'))+
                     '，失败 '+number(failed))
    return lines


def location(definition, rank_values):
    """Count observed target paths, never infer layer count from a recipe."""
    if 'semantic_version' in definition:
        label = {'expert_capacity':'专家合并', 'expert_routing':'专家路由', 'mlp_output':'MLP 输出',
                 'image_patches':'图块投影', 'attention_key_mass':'注意力分母', 'residual_destination':'残差实参', 'matmul_inputs':'矩阵乘操作数',
                 'projection_output':'投影输出', 'vocabulary':'词表投影', 'head_reduction':'词表投影', 'shared_gate':'共享专家门控',
                 'main_cache':'主缓存', 'alias':'状态视图', 'norm':'归一化', 'rotary':'旋转位置',
                 'sampler':'采样器', 'tp_local_quant_sum':'TP 数据求和前的本秩量化'
                 }.get(definition.get('role'),'量化投影')
    else:
        label = SCOPES[definition['scope']]
    paths = [tuple(sorted(t['name'] for t in row.get('targets', []))) for row in rank_values]
    if not paths or not paths[0] or any(re.search(r'[*?\[]',p) for group in paths for p in group):
        return label + ' · 位置数量未核实'
    if any(p != paths[0] for p in paths[1:]):
        return label + '；各 rank 位置不同，见详情'
    layers = {match.group(0) for path in paths[0]
              if (match := re.search(r'(?:^|\.)(?:layers|blocks)\.\d+(?=\.|$)', path))}
    count = f'{len(paths[0])} 个位置'
    if layers:
        count = f'{len(layers)} 层，' + count
    return label + ' · ' + count
