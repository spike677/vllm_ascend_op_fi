"""Join actual TP entry, private operand and completed distributed collective."""
from .contract_dataflow import capture_events, tensor_key
from .foundation_binding import require
from .environment import fingerprint

SCHEMA = 'vllm::all_reduce(Tensor tensor, str group_name) -> Tensor'


def one(values):
    require(len(values) == 1, 'COLLECTIVE_SINGLE_TENSOR')
    tensor_key(values[0]); return values[0]


def same(a, b):
    return all(a[k] == b[k] for k in ('storage_id', 'shape', 'stride', 'offset', 'dtype', 'device'))


def review_pages(pages, fault=False):
    events = capture_events(pages); opened = None; calls = []
    frames = {e['frame']: e for e in events if e['kind'] == 'frame_begin'}
    for end in events:
        if end['kind'] == 'collective_begin':
            require(opened is None, 'COLLECTIVE_OVERLAP'); opened = end
        elif end['kind'] == 'collective_end':
            begin = opened; opened = None
            require(begin is not None and begin['frame'] == end['frame'] and begin['call'] == end['call'], 'COLLECTIVE_CALL_JOIN')
            frame = frames[begin['frame']]; rows = begin['rows']; ids = rows['request_ids']
            require(frame['boundary'] == 'execute_model' and rows['status'] == 'OBSERVED' and ids
                and rows['request_to_row'] == {rid:i for i,rid in enumerate(ids)}
                and len(frame['scheduler_notices']) == 1 and set(frame['scheduler_notices'][0]) == set(ids), 'COLLECTIVE_REQUEST_FRAME')
            require(begin['fault'] is fault and len(begin['members']) > 1
                and len(set(begin['members'])) == len(begin['members']), 'COLLECTIVE_GROUP_REQUIRED')
            part = events[begin['sequence']+1:end['sequence']]
            boundaries = [x for x in part if x['kind'].startswith('collective_boundary_')]
            methods = ['entry','original'] + (['custom'] if begin['custom_op'] else []) + ['communicator','distributed']
            expected = [(m,'begin') for m in methods] + [(m,'end') for m in reversed(methods)]
            require([(x['method'],x['kind'].rsplit('_',1)[-1]) for x in boundaries] == expected, 'COLLECTIVE_REAL_CHAIN_INCOMPLETE')
            n = len(methods)
            for i in range(n):
                require(boundaries[i]['boundary'] == boundaries[2*n-1-i]['boundary']
                    and boundaries[i]['call'] == boundaries[2*n-1-i]['call'] == begin['call'], 'COLLECTIVE_BOUNDARY_JOIN')
            starts = {x['method']:x for x in boundaries[:n]}
            original, communicator, distributed = [starts[m] for m in ('original','communicator','distributed')]
            operand = one(original['inputs']); caller = one(begin['inputs'])
            require(original['reference_sha256'] == original['operand_sha256'], 'COLLECTIVE_REFERENCE_UNPROVEN')
            require(same(operand, one(communicator['inputs'])) and same(operand, one(distributed['inputs']))
                and distributed['reduce_op'] == 'SUM' and distributed['async_op'] is False, 'COLLECTIVE_CONSUMER_UNPROVEN')
            require(original['private_operand'] is fault, 'COLLECTIVE_PRIVATE_OPERAND_REQUIRED')
            require((operand['storage_id'] != caller['storage_id']) if fault else same(operand,caller), 'COLLECTIVE_CALLER_ALIAS')
            if fault:
                require(end['caller_unchanged'] and begin['before_sha256'] == end['after_sha256'], 'COLLECTIVE_CALLER_NOT_RESTORED')
            output = one(end['outputs'])
            require(output['shape'] == caller['shape'] and output['dtype'] == caller['dtype'], 'COLLECTIVE_OUTPUT_LAYOUT')
            for x in boundaries[n+1:]:
                require(same(one(x['outputs']), output), 'COLLECTIVE_OUTPUT_CHAIN')
            ops = [x for x in part if x['kind'] == 'operator' and x['schema'] == SCHEMA]
            # Nested registered operators may hide dispatch events. The exact registered
            # Python function remains mandatory, including its actual args/return.
            require(len(ops) <= int(begin['custom_op']), 'COLLECTIVE_CUSTOM_OP_PATH')
            if begin['custom_op']:
                custom = starts['custom']
                require(custom['schema'] == SCHEMA and custom['group_name'] == begin['group_name']
                    and same(one(custom['inputs']), operand), 'COLLECTIVE_CUSTOM_OP_ARGUMENTS')
            if ops:
                require(same(one(ops[0]['inputs']['tensor']), operand) and same(one(ops[0]['outputs']),output), 'COLLECTIVE_CUSTOM_OP_OPERAND')
                require(ops[0].get('actual_options_complete') is True
                    and ops[0]['actual_options'] == {'group_name':begin['group_name']}, 'COLLECTIVE_GROUP_NAME_OPTIONS')
            calls.append(dict(frame=begin['frame'],requests=ids,members=begin['members'],group_name=begin['group_name'],
                shape=caller['shape'],custom_op=begin['custom_op'],caller_unchanged=end['caller_unchanged']))
    require(opened is None and calls, 'COLLECTIVE_NO_COMPLETE_CALLS')
    # Baseline in-place SUM can leave one rank's operand unchanged when
    # every peer contributes zero. That local fact is not a group invariant.
    # Fault calls still require caller_unchanged above on every rank.
    joined=[{k:v for k,v in call.items() if k!='caller_unchanged'} for call in calls]
    return dict(calls=calls,sha256=fingerprint(calls),frame_sha256=fingerprint(joined),qualification_granted=False)
