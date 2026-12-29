"""Offline join for the row 38 local INT8 round trip followed by TP BF16 SUM.

Runtime providers must match a separately reviewed target build. No library
loading, device access, control actions, or assumption about network encoding.
"""
from hashlib import sha256
from math import prod
from pathlib import PurePosixPath
import re
import struct

import torch

from fault_injection.engines.collective_quant_error import quantize_dequantize
from collective_abi import SOURCES
from replica_routes import check, natural, tp_routes


MAX_ELEMENTS = 32 * 1024 * 1024


def _digest(x):
    return sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def _file(item):
    path = PurePosixPath(item['path'])
    return path.is_absolute() and '..' not in path.parts and _sha(item['sha256'])


def _target(abi, build):
    check(build['image'] == abi['image'] and build['cann'] == abi['cann']
          and build['torch_npu'] == abi['torch_npu'] and build['headers'] == abi['headers']
          and build['abi_check'] == abi['abi_check'] and _sha(build['wheel']), 'STACK_BUILD')
    check((build['source'], build['divisor']) == SOURCES['blue'] and
          build['algorithm'] == 'blue_quant_bf16' and build['transport_compiled'] is True
          and build['control_family'] == 'blue_hccl' and _file(build['elf'])
          and build['elf']['sha256'] not in {x['elf'] for x in abi['arithmetic'].values()},
          'ALGORITHM_BUILD')
    lib = abi['libraries']['libhccl.so']
    check(_file(lib) and lib['requested'] == lib['nearest'] == 'HcclAllReduce', 'ABI_SYMBOL')
    sync = abi['libraries']['libascendcl.so']
    check(_file(sync) and sync['requested'] == sync['nearest'] == 'aclrtSynchronizeStream', 'ABI_SYNC')
    return tuple({k: row[k] for k in ('path', 'sha256', 'build_id')} for row in (lib, sync))


def _payload(event, shape):
    count = prod(shape)
    check(0 < count <= MAX_ELEMENTS and type(event['count']) is int and event['count'] == count,
          'PHYSICAL_COUNT')
    src, sent = event['original'], event['send']
    check(all(isinstance(t, torch.Tensor) and t.device.type == 'cpu' and t.is_contiguous()
              and t.dtype == torch.bfloat16 and tuple(t.shape) == shape for t in (src, sent)),
          'BF16_RECORD')
    expected, metrics = quantize_dequantize(src)
    check(event['step_fp32'] == struct.pack('>f', metrics['step']).hex()
          and bool(torch.isfinite(expected).all())
          and torch.equal(sent.view(torch.int16), expected.view(torch.int16))
          and event['send_sha256'] == _digest(sent), 'LOCAL_ROUNDTRIP')
    check(event['original_unchanged_sha256'] == _digest(src) and event['private_released'] is True,
          'BUFFER_RELEASE')
    return metrics['changed_elements']


def _readback(event, consumer):
    # Tokens are per-process identities, not addresses to compare across ranks.
    sequence = [event[k] for k in ('quantized_at', 'send_at', 'complete_at', 'read_at', 'audit_at')]
    check(all(natural(i) for i in sequence) and sequence == sorted(set(sequence))
          and event['return_code'] == 0 and natural(event['return_code'])
          and event['completion_ok'] is True and event['completion_stream'] == event['stream']
          and event['completion_call'] == event['call_id'], 'STREAM_COMPLETION')
    check(all(type(event[k]) is str and event[k] for k in
              ('stream', 'call_id', 'caller', 'private', 'recv'))
          and event['private'] != event['caller'] and event['private'] == event['recv']
          and event['send_buffer'] == event['private'] and event['reader'] == consumer
          and event['read_origin'] == event['recv'] and event['read_call'] == event['call_id']
          and _sha(event['recv_sha256']) and event['read_sha256'] == event['recv_sha256'],
          'RESULT_READER')


def review_tp_sum(run, tp, boots, reports, *, operation, generation, abi, build, consumers):
    """Read a completed operation. A missing group may not borrow its peer's result."""
    routing = tp_routes(run, tp, reports)
    provider, sync = _target(abi, build)
    check(type(operation) is str and operation and natural(generation) and generation > 0
          and set(boots) == set(tp[0]+tp[1]) and len(set(boots.values())) == len(boots)
          and all(type(b) is str and b for b in boots.values()), 'BOOT_CENSUS')
    records = {r['rank']: r for r in reports}
    seen = set()
    groups = []
    for group in routing['groups']:
        members = group['group']
        changes = []
        other = []
        for index, call in enumerate(group['calls']):
            seq = call['sequence']
            key = (operation, generation, group['engine'], members, seq)
            arguments = [records[r]['calls'][index] for r in members]
            if call['dummy'] or call['route'] != 'BF16_SUM_ARGUMENT':
                check(all(a.get('native') is None for a in arguments), 'UNRELATED_CALL')
                other.append((seq, call['route'], call['dummy']))
                continue
            check(all(a['alias'] is True and a['events'][0]['original'] is True
                      and all(natural(x) for x in a['events'][0]['group'])
                      and all(type(x) is int and x > 0 for x in a['events'][0]['shape'])
                      for a in arguments), 'NATIVE_LAYOUT')
            check(call['site'] in consumers and consumers[call['site']], 'UNREVIEWED_CONSUMER')
            changed, results = [], set()
            observations = set()
            for rank, a in zip(members, arguments):
                event = a.get('native')
                check(type(event) is dict and event['binding'] == key and event['run'] == run
                      and event['rank'] == rank and natural(event['rank'])
                      and event['boot'] == boots[rank] and event['site'] == call['site']
                      and event['communicator'] == 'TP' and event['members'] == members
                      and all(natural(i) for i in event['members']),
                      'CALL_BINDING')
                check(type(event['round']) is str and event['round'] and natural(event['layer'])
                      and type(event['group_id']) is str and event['group_id']
                      and event['group_id'] == a['group_id'] and event['round'] == a['round']
                      and event['layer'] == a['layer'] and event['stream'] == a['stream']
                      and event['private'] == a['argument'] and event['caller'] == a['caller'],
                      'CALL_ARGUMENT')
                observations.add((event['round'], event['group_id'], event['layer']))
                check(event['image'] == build['image'] and event['wheel'] == build['wheel']
                      and event['source'] == build['source'] and event['elf'] == build['elf']
                      and event['algorithm'] == build['algorithm'] and event['provider'] == provider
                      and event['symbol'] == 'HcclAllReduce' and event['resolved_at_call'] is True
                      and event['sync_provider'] == sync and event['sync'] == 'aclrtSynchronizeStream'
                      and event['load_order_verified'] is True,
                      'ACTUAL_PROVIDER')
                check(event['op'] == 'SUM' and event['dtype'] == 'BF16'
                      and event['tp_sequence'] == seq and natural(event['tp_sequence'])
                      and event['invocations'] == 1 and natural(event['invocations']), 'NATIVE_OPERATION')
                token = (rank, event['call_id'])
                check(token not in seen, 'REPLAYED_CALL')
                seen.add(token)
                changed.append(_payload(event, call['shape']))
                _readback(event, consumers[call['site']])
                results.add(event['recv_sha256'])
            check(len(observations) == 1, 'TP_ROUND')
            check(len(results) == 1, 'SUM_RESULT_DISAGREEMENT')
            changes.append(dict(sequence=seq, changed_by_rank=changed, any_delta=any(changed)))
        groups.append(dict(engine=group['engine'], members=members, comparisons=changes,
                           other_calls=other, observed_delta=any(c['any_delta'] for c in changes)))
    return dict(groups=groups, all_groups_changed=all(g['observed_delta'] for g in groups),
                native_proven=False, qualification_granted=False, network_encoding_proven=False, offline=True)
