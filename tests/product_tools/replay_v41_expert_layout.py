"""Replay the reviewed V4.1 expert parameter constructors with storage-free tensors.

Only the three pinned framework files are interpreted. Model metadata is JSON
data. No model import, checkpoint read, device selection or operator launch.
"""
import argparse
import ast
import __future__
from collections import Counter
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from artifact_comparison import CONFIG, QUANT, read

CONFIGURATION = 'quantization/configs/modelslim_config.py'
FOUR = 'quantization/methods/w4a8/w4a8.py'
EIGHT = 'quantization/methods/w8a8/w8a8_dynamic.py'
PINNED = {
    CONFIGURATION: '8759ea7d1574fa0dbb148a0c766418eb7edbcd9310a26f36987ded4669fac9f8',
    FOUR: '8e189bbc84e741872cfcc3a1ddd01412fd508790784fbf9e083056eff42ad673',
    EIGHT: '8314754de99ed2ad1be71e75a2ae25eade6db43ea1542b32c0ea76d207b27e9f',
}
LABELS = ('W4A8_DYNAMIC', 'W8A8_DYNAMIC')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def methods(root, path, owner, names, **env):
    data = (root/path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == PINNED[path], 'UNREVIEWED_SOURCE')
    tree = ast.parse(data)
    if owner:
        tree, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner]
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    require({f.name for f in selected} == set(names) and not any(f.decorator_list for f in selected),
            'UNREVIEWED_METHOD')
    env.update(torch=torch, logger=logging.getLogger(__name__))
    exec(compile(ast.Module(body=selected, type_ignores=[]), path, 'exec',
                 flags=__future__.annotations.compiler_flag, dont_inherit=True), env)
    return NS(**{name:env[name] for name in names})


def lookup(root):
    return methods(root, CONFIGURATION, None, ['_find_quant_description_key', '_is_missing_v_shard',
                   '_resolve_fused_packed_shard_keys', 'get_quant_type_for_layer']).get_quant_type_for_layer


def parameters(root, label, local, mid, hidden):
    require(label in LABELS, 'UNREVIEWED_SCHEME')
    four = label == LABELS[0]
    cls = 'AscendW4A8DynamicFusedMoEMethod' if four else 'AscendW8A8DynamicFusedMoEMethod'
    fn = 'get_dynamic_quant_param_modelslim' if four else 'get_dynamic_quant_param'
    api = methods(root, FOUR if four else EIGHT, cls, ['get_weight', fn, 'get_fused_mc2_weights'],
                  _MODELSLIM_SCALE_BIAS_PARTITIONS=16, _INT4_VALUES_PER_BYTE=2,
                  COMPRESSED_TENSORS_METHOD='compressed-tensors', MoEWeights=NS,
                  MoECommType=NS(FUSED_MC2=3), _EXTRA_CTX=NS(use_mega_moe=False, moe_comm_type=3),
                  get_ascend_config=lambda:NS(enable_fused_mc2=1))
    # EP active, no redundancy or mixed placement. Intermediate size is not
    # split again by TP. Only the initial allocation shapes are checked here.
    mode = NS(quant_method='ascend', tp_size=1, use_expert_weight_list=False)
    args = (mode, local, mid, hidden)
    with torch.device('meta'):
        x = api.get_weight(*args, torch.bfloat16)
        extra = (api.get_dynamic_quant_param_modelslim(*args) if four else
                 api.get_dynamic_quant_param(*args, torch.bfloat16))
        x.update(extra)
        require(all(t.is_meta for t in x.values()), 'STORAGE')
        layer = NS(**x, activation='silu')
        if not four:
            # Stand-ins for the fused scales and the explicit empty compensation
            # placeholders in process_weights_after_loading (lines 293-297).
            layer.fused_w1_scale = torch.empty_like(x['w13_weight_scale'], dtype=torch.int64)
            layer.fused_w2_scale = torch.empty_like(x['w2_weight_scale'], dtype=torch.int64)
            layer.fused_w1_scale_bias = [torch.empty(0, dtype=torch.float32)]
            layer.fused_w2_scale_bias = [torch.empty(0, dtype=torch.float32)]
        w = api.get_fused_mc2_weights(mode, layer)
        bias = [w.w1_scale_bias[0].numel(), w.w2_scale_bias[0].numel()]
        require(all((count>0) == four for count in bias), 'COMPENSATION_SOURCE')
    return dict(cls=cls, pre_load={k:dict(shape=list(t.shape), dtype=str(t.dtype)) for k,t in x.items()},
                main_weight_bytes=sum(t.numel()*t.element_size() for k,t in x.items() if k.endswith('_weight')),
                simulated_fused_non_mega_bias_elements=bias, packing_or_compute_executed=False)


def every_expert(meta, layer, count, expected):
    for e in range(count):
        for p in ('w1','w2','w3'):
            part = f'layers.{layer}.ffn.experts.{e}.{p}.'
            for suffix in ('weight','weight_scale','weight_offset'):
                require(meta.get(part+suffix) == expected, 'EXPERT_KEY '+part+suffix)
            require((part+'scale_bias' in meta) == (expected == LABELS[0]), 'SCALE_BIAS '+part)


def replay(root, directory, ep):
    config, chash = read(directory/CONFIG)
    meta, qhash = read(directory/QUANT)
    require(config['model_type'] == 'deepseek_v41' and config['dtype'] == 'bfloat16'
            and config['quantization_config']['quant_method']=='ascend', 'MODEL')
    c = config['text_config']
    n, h, m = c['n_routed_experts'], c['hidden_size'], c['moe_intermediate_size']
    require(all(type(v) is int and v > 0 for v in (n,h,m,c['num_hidden_layers'],ep))
            and n%ep == 0 and h%2==0 and c['hidden_act']=='silu', 'GEOMETRY')
    choose = lookup(root)
    # The modelslim expansion uses expert 0. Audit every other physical label
    # independently in the checkpoint namespace, before assigning any layout.
    packed = {'experts':[f'experts.0.w{i}' for i in (1,2,3)]}
    plans = []
    for i in range(c['num_hidden_layers']):
        key = f'layers.{i}.ffn.experts'
        label = choose(meta, key, packed)
        require(label in LABELS, 'EXPERT_TYPE')
        every_expert(meta, i, n, label)
        plans.append(label)
    # Deliberately alter a separate dictionary. A representative lookup may
    # miss a mismatch at the far end of the expert table.
    mismatch = f'layers.0.ffn.experts.{n-1}.w3.weight'
    other = LABELS[1] if plans[0] == LABELS[0] else LABELS[0]
    bad = dict(meta)
    bad[mismatch] = other
    require(choose(bad, 'layers.0.ffn.experts', packed) == plans[0], 'PROBE_CHANGED')
    try:
        every_expert(bad, 0, n, plans[0])
    except ValueError as error:
        require(str(error) == 'EXPERT_KEY '+mismatch, 'UNEXPECTED_REJECTION')
    else:
        raise AssertionError('late expert mismatch accepted')
    return dict(config_sha256=chash, quant_sha256=qhash, ep=ep, local=n//ep,
                counts=dict(Counter(plans)), gate=meta['layers.0.ffn.gate.weight'],
                weights_checked=len(plans)*n*3, mismatch_rejected=mismatch,
                layouts={label:parameters(root, label, n//ep, m, h) for label in sorted(set(plans))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ascend_source',type=Path)
    parser.add_argument('metadata',type=Path)
    parser.add_argument('--ep',type=int,required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.ascend_source,args.metadata,args.ep),sort_keys=True,indent=2))
