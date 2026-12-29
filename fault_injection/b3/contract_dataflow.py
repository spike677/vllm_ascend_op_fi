"""Pure, fail-closed joins over a complete readonly capture.

Schema rules are reviewed code inputs, never learned from an observed name.
Results are evidence fragments, not admission or deployment PASS records.
"""
from dataclasses import dataclass
import math
import torch
from .environment import fingerprint


@dataclass(frozen=True)
class SchemaRule:
    schema: str
    kind: str  # numeric, copy, alias, metadata
    inputs: tuple[str, ...]
    output: int = 0

    def __post_init__(self):
        parsed = torch._C.parse_schema(self.schema)
        if self.kind not in ('numeric', 'copy', 'alias', 'metadata'):
            raise ValueError('DATAFLOW_RULE_KIND')
        if not self.inputs or not set(self.inputs) <= {a.name for a in parsed.arguments}:
            raise ValueError('DATAFLOW_RULE_ARGUMENT')
        if self.kind != 'metadata' and any(a.alias_info and a.alias_info.is_write for a in parsed.arguments):
            raise ValueError('DATAFLOW_MUTATING_RULE_REQUIRES_SEPARATE_CONTRACT')
        if self.kind in ('copy', 'alias') and (len(self.inputs) != 1 or not 0 <= self.output < len(parsed.returns)):
            raise ValueError('DATAFLOW_COPY_RETURN')


def tensor_key(value):
    if (not isinstance(value, dict) or value.get('opaque_tensor') or
        not isinstance(value.get('storage_id'), str) or not value.get('storage_id') or
        not isinstance(value.get('shape'), list) or not isinstance(value.get('stride'), list) or
        len(value['shape']) != len(value['stride']) or
        not all(type(x) is int and x >= 0 for x in value['shape']) or
        not all(type(x) is int and x >= 0 for x in value['stride']) or
        type(value.get('offset')) is not int or value['offset'] < 0 or
        not isinstance(value.get('dtype'), str) or not isinstance(value.get('device'), str)):
        raise ValueError('DATAFLOW_TENSOR_METADATA_INCOMPLETE')
    return (value['storage_id'], tuple(value['shape']), tuple(value['stride']),
            value['offset'], value['dtype'], value['device'], value.get('version'))


def capture_events(pages):
    if not pages:
        raise ValueError('DATAFLOW_CAPTURE_EMPTY')
    events, cursor, identity = [], 0, None
    for page in pages:
        if page.get('sha256') != fingerprint({k: v for k, v in page.items() if k != 'sha256'}):
            raise ValueError('DATAFLOW_PAGE_SHA')
        if (not page.get('complete') or page.get('truncated') or page.get('errors') or
            page.get('active_frames') != 0 or page.get('cursor') != cursor):
            raise ValueError('DATAFLOW_CAPTURE_INCOMPLETE')
        current = (page.get('capture_id'), page.get('rank'), page.get('total_events'))
        if identity is not None and current != identity:
            raise ValueError('DATAFLOW_CAPTURE_IDENTITY_CHANGED')
        identity = current
        for row in page['events']:
            if row.get('sequence') != len(events):
                raise ValueError('DATAFLOW_EVENT_SEQUENCE')
            events.append(row)
        cursor += len(page['events'])
        if page.get('next_cursor') != cursor:
            raise ValueError('DATAFLOW_NEXT_CURSOR')
    if cursor != identity[2]:
        raise ValueError('DATAFLOW_MISSING_PAGE')
    return events


class DataflowIndex:
    def __init__(self, pages, rules):
        self.events = capture_events(pages)
        self.rules = {}
        for rule in rules:
            if rule.schema in self.rules:
                raise ValueError('DATAFLOW_DUPLICATE_SCHEMA_RULE')
            self.rules[rule.schema] = rule
        self.frames = {}
        opened = None
        for row in self.events:
            if row['kind'] == 'frame_begin':
                if opened is not None or row['frame'] in self.frames:
                    raise ValueError('DATAFLOW_FRAME_OVERLAP')
                opened = row['frame']; self.frames[opened] = row
            elif row['kind'] == 'frame_end':
                if opened != row['frame']:
                    raise ValueError('DATAFLOW_FRAME_END')
                opened = None
            elif opened != row.get('frame'):
                raise ValueError('DATAFLOW_EVENT_OUTSIDE_FRAME')
        if opened is not None:
            raise ValueError('DATAFLOW_FRAME_NOT_CLOSED')

    def consumers(self, producer_sequence, output_index=0, *, stop_at_first_numeric=False):
        producer = self.events[producer_sequence]
        if producer['kind'] not in ('module_output', 'operator', 'parameter_source'):
            raise ValueError('DATAFLOW_PRODUCER_REQUIRED')
        output = producer['outputs'][output_index]
        pending = {tensor_key(output): []}
        found, blockers = [], []
        frame = producer['frame']
        for event in self.events[producer_sequence + 1:]:
            if event['kind'] == 'frame_end':
                break
            if event['kind'] != 'operator' or event['frame'] != frame:
                continue
            values = {name: [(tensor_key(t), t) for t in tensors]
                      for name, tensors in event['inputs'].items()}
            touched = [(name, key, value) for name, tensors in values.items()
                       for key, value in tensors if key in pending]
            # A different view/version of the same allocation is not an exact
            # join. Do not silently skip a possible mutation or partial read.
            storage = {k[0] for k in pending}
            ambiguous = [t for tensors in values.values() for key, t in tensors
                         if key[0] in storage and key not in pending]
            if ambiguous:
                blockers.append(dict(sequence=event['sequence'], reason='ALIAS_OR_VERSION_JOIN_UNPROVEN'))
            if not touched:
                continue
            rule = self.rules.get(event['schema'])
            if rule is None:
                blockers.append(dict(sequence=event['sequence'], reason='FULL_SCHEMA_NOT_REVIEWED', schema=event['schema']))
                continue
            parsed = torch._C.parse_schema(rule.schema)
            if (event['name'] != parsed.name or event['overload'] != parsed.overload_name or
                event['namespace'] != parsed.name.split('::')[0]):
                raise ValueError('DATAFLOW_SCHEMA_IDENTITY_MISMATCH')
            for argument, key, tensor in touched:
                if argument not in rule.inputs:
                    blockers.append(dict(sequence=event['sequence'], reason='ARGUMENT_ROLE_NOT_REVIEWED', argument=argument))
                    continue
                if rule.kind == 'metadata':
                    continue
                edge = dict(sequence=event['sequence'], call_id=event['call_id'], schema=rule.schema,
                            argument=argument, kind=rule.kind, frame=frame)
                if rule.kind == 'numeric':
                    found.append(dict(producer_sequence=producer_sequence, consumer=edge,
                                      copy_alias_chain=pending[key]))
                else:
                    outputs = event['outputs']
                    if rule.output >= len(outputs):
                        blockers.append(dict(sequence=event['sequence'], reason='COPY_OUTPUT_MISSING'))
                        continue
                    target = outputs[rule.output]
                    newkey = tensor_key(target)
                    if math.prod(target['shape']) != math.prod(tensor['shape']):
                        blockers.append(dict(sequence=event['sequence'], reason='COPY_ELEMENT_MAPPING_UNPROVEN'))
                        continue
                    if rule.kind == 'alias' and target['storage_id'] != tensor['storage_id']:
                        blockers.append(dict(sequence=event['sequence'], reason='ALIAS_STORAGE_CHANGED'))
                        continue
                    pending[newkey] = pending[key] + [edge]
            if found and stop_at_first_numeric:
                break
        result = dict(status='OBSERVED' if found and not blockers else 'UNKNOWN',
                      producer_sequence=producer_sequence, frame=frame, consumers=found, blockers=blockers,
                      reason=None if found and not blockers else 'NUMERIC_CONSUMER_OR_JOIN_UNPROVEN',
                      injection_allowed=False, qualification_granted=False)
        result['sha256'] = fingerprint(result)
        return result
