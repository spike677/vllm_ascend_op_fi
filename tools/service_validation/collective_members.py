"""Independent CPU member diagnostics for row 38. No HCCL calls or registrations."""
import torch

from fault_injection.b3.collective_reference import reference as ternary
from fault_injection.engines.collective_quant_error import quantize_dequantize
from replica_routes import check, checked_tp, natural


def _bits(tensor):
    return tensor.contiguous().view(torch.int16).to(torch.int32).bitwise_and(65535)


def _sum(rows):
    return rows.float().sum(dim=0).bfloat16()


def _roundtrip(rows):
    return torch.stack([quantize_dequantize(x)[0] for x in rows])


def _inputs(ordered, universe):
    # Global ID determines the column. Local ordinal determines its power of two.
    x = torch.zeros((len(ordered), len(universe)*8+1), dtype=torch.bfloat16)
    for slot, rank in enumerate(ordered):
        start = 8*universe.index(rank)
        x[slot, start:start+8] = torch.tensor([127, .5, 1.5, 2.5, -1.5, 7, 64, 126])*2**slot
        x[slot, -1] = 2**slot
    return x


def member_cases(tp):
    """Include unequal inputs as well as the limitation of equal-input probes."""
    members = checked_tp('cpu-only', tp)
    universe = sorted(members)
    cases = []
    for engine, group in enumerate(tp):
        original = _inputs(group, universe)
        sent = _roundtrip(original)
        result = _sum(sent)
        for i, r in enumerate(group):
            start = 8*universe.index(r)
            check(result[start:start+8].tolist() == [x*2**i for x in (127,0,2,2,-2,7,64,126)],
                  'ROUND_HALF_EVEN')
        check(result[-1].item() == 2**len(group)-1, 'ORDINAL_TAG')
        peer = (tp[1-engine][0], *group[1:])
        variants = {
            'cross_dp': _roundtrip(_inputs(peer, universe)),
            'logical_assignment_reversed': _roundtrip(_inputs(group[::-1], universe)),
            'missing_sender': sent[:-1],
            'duplicated_sender': sent[:1].expand_as(sent),
            'switched_off': original,
            'ternary': torch.stack([ternary(x, 'signed_zero') for x in original]),
            'shared_peak': quantize_dequantize(original)[0],
        }
        diffs = {k: int((_bits(result) != _bits(_sum(rows))).sum().item())
                 for k, rows in variants.items()}
        check(all(n > 0 for n in diffs.values()), 'UNDETECTED_VARIATION')
        # Permuting the already-encoded operands is distinct from reassigning slots.
        check(torch.equal(_bits(result), _bits(_sum(sent.flip(0)))), 'SUM_ORDER')
        equal = {r: sent[0] for r in members}
        check(torch.equal(_sum(torch.stack([equal[r] for r in peer])),
                          _sum(torch.stack([equal[r] for r in group]))), 'EQUAL_CONTROL')
        cases.append(dict(members=list(group), inputs_bf16=_bits(original).tolist(),
                          expected_local_bf16=_bits(sent).tolist(),
                          expected_sum_bf16=_bits(result).tolist(), different_words=diffs,
                          wire_order_observable_from_sum=False))
    return cases


def compare_samples(tp, samples):
    """Only compare the dedicated test vectors. Actual business receipts are separate."""
    check(type(samples) is list and len(samples) == 2, 'TP_GROUP_COUNT')
    outputs = []
    for group, ref, sample in zip(tp, member_cases(tp), samples):
        check(type(sample) is dict and sample.get('members') == list(group)
              and all(natural(i) for i in sample['members']), 'TP_MEMBER_ORDER')
        for key in ('inputs_bf16', 'expected_local_bf16', 'expected_sum_bf16'):
            values = sample.get(key)
            check(type(values) is list and values == ref[key], 'TP_WORDS')
            rows = [values] if key == 'expected_sum_bf16' else values
            check(all(type(row) is list and all(natural(v) for v in row) for row in rows), 'TP_WORDS')
        outputs.append(dict(members=list(group), different_words=ref['different_words'],
                            identical_operands_detect_replacement=False,
                            order_proven_by_sum=False, native_proven=False))
    return outputs
