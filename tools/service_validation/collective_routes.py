"""Replay reviewed communicator branches on CPU. No imports from an installed NPU stack.

Only the local calls into the distribution API are recorded. No process group is
created and the returned numbers are not a model of a global reduction.
"""
from __future__ import annotations

import argparse
import ast
from enum import Enum
from hashlib import sha256
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

BASE = 'vllm/distributed/device_communicators/base_device_communicator.py'
MODULE = 'vllm_ascend/distributed/device_communicators/'
NPU = MODULE + 'npu_communicator.py'
INT = MODULE + 'int8_all_reduce.py'
MX = MODULE + 'mxfp8_all_reduce.py'
FAMILY = Enum('AscendDeviceType', 'A2 A3 A5')


def require(ok, name):
    if not ok:
        raise ValueError(name)


def reviewed(root, sources, path):
    raw = (root / path).read_bytes()
    require(sha256(raw).hexdigest() == sources[path], 'UNREVIEWED_STACK_SOURCE')
    return ast.parse(raw, filename=path)


def declaration(tree, name):
    result, = [node for node in tree.body if getattr(node, 'name', None) == name]
    return result


def install_definitions(namespace, path, nodes):
    # Only offline fixtures use AST-selected, unmodified definitions. Never packaged.
    exec(compile(ast.Module(nodes, type_ignores=[]), path, 'exec'), namespace)


def declared_constants(tree):
    return [node for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))
            and isinstance((node.targets[0] if isinstance(node, ast.Assign) else node.target), ast.Name)
            and (node.targets[0] if isinstance(node, ast.Assign) else node.target).id.startswith('_')]


class BaseFixture:
    def __init__(self, cpu, device, group, name, **kwargs):
        self.world_size = len(group)
        self.device_group = group
        self.unique_name = name


class LocalCalls:
    ReduceOp = SimpleNamespace(MAX='MAX')
    get_world_size = staticmethod(len)

    def __init__(self):
        self.events = []

    def all_reduce(self, x, op='SUM', *, group):
        self.events.append(dict(op=op, dtype=str(x.dtype), group=list(group),
                                shape=list(x.shape), original=x is self.input))


def fixture(root, sources, family):
    dist = LocalCalls()
    config = SimpleNamespace(enable=False, quant_dtype=None, min_numel=None)
    npu = SimpleNamespace(
        npu_quantize=lambda x,s,z,d,t,b: (x.float()/s).round().to(d),
        npu_anti_quant=lambda x,s,dst_dtype: (x.float()*s).to(dst_dtype))
    env = dict(torch=SimpleNamespace(bfloat16=torch.bfloat16, int8=torch.int8,
                                     linalg=torch.linalg, npu=SimpleNamespace(current_device=lambda: 0)),
               torch_npu=npu, dist=dist, logging=logging, logger=Mock(isEnabledFor=lambda *_: False),
               AscendDeviceType=FAMILY, get_ascend_device_type=lambda: FAMILY[family],
               get_ascend_config=lambda: SimpleNamespace(quantized_all_reduce_config=config),
               _NpuAll2AllManager=lambda *_: None)
    base = declaration(reviewed(root, sources, BASE), 'DeviceCommunicatorBase')
    fn = declaration(base, 'all_reduce')
    install_definitions(env, BASE, [fn])
    env['DeviceCommunicatorBase'] = type('DeviceCommunicatorBase', (BaseFixture,), {'all_reduce':env['all_reduce']})
    cls = declaration(reviewed(root, sources, NPU), 'NPUCommunicator')
    direct = any(getattr(n, 'name', '') == 'all_reduce' for n in cls.body)
    if direct:
        int_tree = reviewed(root, sources, INT)
        mx_tree = reviewed(root, sources, MX)
        install_definitions(env, INT, declared_constants(int_tree) + [
            declaration(int_tree, 'default_min_numel'), declaration(int_tree, 'QuantizedAllReduce')])
        install_definitions(env, MX, declared_constants(mx_tree) + [declaration(mx_tree,'Mxfp8AllReduce')])
    install_definitions(env, NPU, [cls])
    return env['NPUCommunicator'], config, dist, direct


def classify(events, members, operand_shape, output_alias):
    """Describe a communicator call. A match is never proof of an HCCL call."""
    group = list(members)
    shape = list(operand_shape)
    require(len(group) > 1 and len(set(group)) == len(group), 'MEMBERS')
    require(len(shape) > 0 and all(type(i) is int and i>0 for i in shape), 'OPERAND')
    require(events and all(e['group'] == group for e in events), 'GROUP')
    if len(events) == 1:
        e = events[0]
        if (e['op'], e['dtype'], e['shape'], e['original'], output_alias) == (
                'SUM', 'torch.bfloat16', shape, True, True):
            return 'BF16_SUM_ARGUMENT'
    if len(events) == 2:
        a,b = events
        if (a['op'], a['dtype'], a['shape'], a['original']) == ('MAX','torch.float32',[shape[-1]],False):
            if (b['op'], b['dtype'], b['shape'], b['original'], output_alias) == (
                    'SUM','torch.int8',shape,False,False):
                return 'FRAMEWORK_CHANNEL_MAX_INT8_SUM'
    return 'UNRESOLVED'


def replay(root, evidence, family):
    cls, config, dist, direct = fixture(root, evidence['files'], family)
    examples = []
    for size in (2,8):
        group = tuple(range(size))
        for mode in (['off', 'int8', 'mxfp8'] if direct else ['inherited']):
            config.enable = mode not in ('off','inherited')
            config.quant_dtype = mode
            config.min_numel = None
            case = dict(group=list(group), mode=mode)
            try:
                communicator = cls(group, device_group=group, unique_name='fixture-tp')
            except RuntimeError as error:
                require(mode=='mxfp8' or (mode=='int8' and family=='A3'), 'UNEXPECTED_REJECT')
                examples.append(dict(case, construction_rejected=str(error)))
                continue
            wrapper = getattr(communicator,'quantized_ar',None)
            require(mode != 'mxfp8' and (mode != 'int8' or family == 'A2'), 'REVIEW_NEW_BRANCH')
            if wrapper is not None:
                # Check the real default gates without allocating a full-size payload.
                n = wrapper.min_numel
                probes = [torch.empty((rows, 2048), dtype=torch.bfloat16, device='meta')
                          for rows in (n//2048-1, n//2048)]
                checks = [wrapper._skip_reason(t) for t in probes]
                require(checks == ['below_threshold', None], 'THRESHOLD')
                case.update(default_min_numel=n, default_2048_rows=[p.shape[0] for p in probes],
                            skip_reasons=checks, max_q=wrapper.max_q)
                # A small override on a separate CPU fixture exercises both branches.
                config.min_numel = 128
                communicator = cls(group, device_group=group, unique_name='fixture-tp')
                case.update(fixture_min_numel=128)
            calls = []
            for rows in (1,2):
                x = torch.linspace(-4, 4, steps=rows*64).view(rows, 64).bfloat16()
                dist.input = x
                dist.events = []
                y = communicator.all_reduce(x)
                alias = y.data_ptr() == x.data_ptr()
                route = classify(dist.events, group, x.shape, alias)
                expected = ('FRAMEWORK_CHANNEL_MAX_INT8_SUM' if wrapper is not None and rows==2
                            else 'BF16_SUM_ARGUMENT')
                require(route == expected, 'ROUTE')
                calls.append(dict(events=dist.events, output_alias=alias, route=route))
            examples.append(dict(case, calls=calls))
    return dict(image=evidence['image'], archive=evidence['archive'], communicator_override=direct,
                family_fixture=family, cases=examples, qualified=False, devices_used=False,
                real_collective=False, actual_dispatch=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('records', type=Path)
    parser.add_argument('sources', type=Path)
    args = parser.parse_args()
    source_file = args.records/'comm38-paths.json'
    index = json.loads(source_file.read_bytes())
    results = {k: replay(args.sources/k, index[k], 'A'+k[1]) for k in ('q2','q3','v2','v3')}
    doc = dict(sha256_index=sha256(source_file.read_bytes()).hexdigest(), stacks=results,
               tool_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
               scope='CPU method replay only. No group communication or numerical qualification.')
    (args.records/'comm38-routes.json').write_text(json.dumps(doc, sort_keys=True, indent=2)+'\n',
                                                  encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
