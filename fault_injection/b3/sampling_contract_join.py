"""C22 proof from full, sealed producer and consumer events."""
from .contract_dataflow import capture_events, tensor_key
from .foundation_binding import require
from .environment import fingerprint
from .sampling_contract_observer import EXP, DIV, ARGMAX
from .sampling_stream_observer import review_stream_calls


def one(values):
    require(len(values) == 1, 'SAMPLING_SINGLE_TENSOR_REQUIRED')
    tensor_key(values[0])
    return values[0]


def review_pages(pages, handler=None):
    events = capture_events(pages); calls = []; opened = None
    frames = {e['frame']: e for e in events if e['kind'] == 'frame_begin'}
    for e in events:
        if e['kind'] == 'sampling_begin':
            require(opened is None, 'SAMPLING_OVERLAPPING_CALLS'); opened = e
        elif e['kind'] == 'sampling_end':
            begin = opened; opened = None
            require(begin is not None and begin['call'] == e['call'] and begin['frame'] == e['frame'], 'SAMPLING_CALL_JOIN')
            frame = frames[begin['frame']]
            require(frame['boundary'] == 'sample_tokens' and frame['preceding_execute_frame'] is not None,
                'SAMPLING_EXECUTE_PREDECESSOR')
            rows = begin['rows']; ids = rows['request_ids']
            require(rows['status'] == 'OBSERVED' and ids and len(set(ids)) == len(ids)
                and rows['request_to_row'] == {rid: i for i, rid in enumerate(ids)}
                and set(frame['preceding_scheduled']) == set(ids), 'SAMPLING_REQUEST_ROWS')
            part = events[begin['sequence'] + 1:e['sequence']]
            ready = [x for x in part if x['kind'] == 'sampling_noise_ready']
            require(len(ready) == 1 and ready[0]['call'] == begin['call'], 'SAMPLING_NOISE_READY_REQUIRED')
            ready = ready[0]; noise = one(ready['noise']); probs = one(begin['inputs'])
            require(probs['shape'] == noise['shape'] and len(noise['shape']) == 2 and noise['shape'][0] == len(ids)
                and noise['shape'][1] > 1 and probs['dtype'] == noise['dtype'] == 'torch.float32'
                and probs['device'] == noise['device'] and noise['stride'] == [noise['shape'][1], 1], 'SAMPLING_NOISE_PROBS_LAYOUT')
            nrows, width = noise['shape']
            producers = [x for x in part if x['kind'] == 'operator' and x['schema'] == EXP]
            division = [x for x in part if x['kind'] == 'operator' and x['schema'] == DIV]
            selectors = [x for x in part if x['kind'] == 'operator' and x['schema'] == ARGMAX]
            require(producers and len(division) == len(selectors) == 1, 'SAMPLING_ACTUAL_OPERATORS_REQUIRED')
            division, selector = division[0], selectors[0]
            require(all(x.get('actual_options_complete') is True and x['sampling_call'] == begin['call']
                for x in producers + [division, selector]), 'SAMPLING_OPTIONS_REQUIRED')
            stream = [x for x in part if x['kind'].startswith('sampling_stream_')]
            require(len({fingerprint(x['stream']) for x in producers}) == 1, 'SAMPLING_PRODUCER_STREAM_CHANGED')
            dependency = review_stream_calls(stream, producers[0]['stream'], division['stream'])
            require(max(x['sequence'] for x in producers) < stream[0]['sequence'] < stream[-1]['sequence']
                < ready['sequence'] < division['sequence'] < selector['sequence'], 'SAMPLING_EXECUTION_ORDER')
            written = {}
            for x in producers:
                q = one(x['inputs']['self'])
                require(q['storage_id'] == noise['storage_id'] and q['dtype'] == noise['dtype']
                    and q['device'] == noise['device'] and x['lambd'] == 1.0, 'SAMPLING_EXPONENTIAL_SOURCE')
                if q['shape'] == noise['shape'] and q['offset'] == noise['offset'] and q['stride'] == noise['stride']:
                    require(x['global_generator'] and not x['generator_rows'], 'SAMPLING_WHOLE_NOISE_GENERATOR')
                    for i in range(nrows): written[i] = 'global'
                else:
                    row, remainder = divmod(q['offset'] - noise['offset'], width)
                    require(remainder == 0 and 0 <= row < nrows and q['shape'] == [width] and q['stride'] == [1]
                        and not x['global_generator'] and x['generator_rows'] == [row], 'SAMPLING_ROW_GENERATOR_JOIN')
                    written[row] = 'request'
            require(set(written) == set(range(nrows)) and sorted(i for i, kind in written.items() if kind == 'request')
                == begin['generator_rows'], 'SAMPLING_NOISE_ROW_COVERAGE')
            require(tensor_key(one(division['inputs']['self'])) == tensor_key(probs), 'SAMPLING_PROBS_CONSUMER_JOIN')
            rhs = one(division['inputs']['other'])
            require(rhs['shape'] == noise['shape'] and rhs['dtype'] == noise['dtype'] and rhs['device'] == noise['device']
                and division['handler'] == handler and division['private_noise'] == (handler is not None)
                and division['reference_sha256'] == division['actual_sha256'], 'SAMPLING_PRIVATE_NOISE_PROOF')
            require((rhs['storage_id'] != noise['storage_id']) == (handler is not None), 'SAMPLING_PRIVATE_STORAGE')
            divided, selected_input = one(division['outputs']), one(selector['inputs']['self'])
            # Dispatcher records the in-place result before the outer autograd
            # version bump. In inference tensors both versions are absent.
            before_version, after_version = divided.get('version'), selected_input.get('version')
            version_ok = (before_version is None and after_version is None) or (
                type(before_version) is int and type(after_version) is int and after_version == before_version + 1)
            intervening = [x for x in part if x['kind'] == 'operator'
                and division['sequence'] < x['sequence'] < selector['sequence']]
            require(tensor_key(divided)[:-1] == tensor_key(selected_input)[:-1] and version_ok and not intervening
                and selector['dim'] in (-1, 1) and selector['keepdim'] is False, 'SAMPLING_SELECTOR_JOIN')
            selected, result = one(selector['outputs']), one(e['outputs'])
            require(selected['storage_id'] == result['storage_id'] and selected['offset'] == result['offset']
                and selected['dtype'] == result['dtype'] == 'torch.int64' and result['shape'] == [nrows], 'SAMPLING_RESULT_JOIN')
            require(e['original_noise_unchanged'] is True and e['noise_sha256'] == ready['noise_sha256'], 'SAMPLING_ORIGINAL_NOISE_PROOF')
            calls.append(dict(frame=begin['frame'], requests=ids, producer_count=len(producers),
                dependency=dependency, division=division, original_noise_sha256=e['noise_sha256']))
    require(opened is None and calls, 'SAMPLING_CAPTURE_NO_COMPLETE_RANDOM_CALL')
    return dict(status='OBSERVED', calls=calls, sha256=fingerprint(calls),
        frame_sha256=fingerprint([dict(frame=x['frame'], requests=x['requests']) for x in calls]), qualification_granted=False)
