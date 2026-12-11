"""Validate developer semantic proposals against sealed source, not AI authority.

This checks citations and explicit calls. It cannot establish semantic truth,
runtime execution or approval. Its output is not a runtime adapter registry.
"""
import ast
import hashlib


def evidence(source, symbol):
    resolved = source.resolve(symbol)
    if resolved['status'] != 'RESOLVED_SOURCE':
        raise ValueError('EVIDENCE_SYMBOL_UNRESOLVED:' + symbol)
    raw = (source.root / resolved['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != resolved['sha256']:
        raise ValueError('SOURCE_CHANGED_AFTER_PARSE:' + resolved['path'])
    excerpt = b''.join(raw.splitlines(keepends=True)[resolved['line'] - 1:resolved['end_line']])
    return dict(symbol=resolved['symbol'], path=resolved['path'], sha256=resolved['sha256'],
                start_line=resolved['line'], end_line=resolved['end_line'],
                excerpt_sha256=hashlib.sha256(excerpt).hexdigest())


def validate(source, graph, profile):
    if profile.get('schema') != 'dcat.developer-model-profile.v1':
        raise ValueError('PROFILE_SCHEMA')
    if profile.get('executable') is not False or profile.get('qualification_granted') is not False:
        raise ValueError('DEVELOPER_PROPOSAL_CANNOT_GRANT_EXECUTION')
    if profile['implementation'] != graph['root'] or profile['image_digest'] != graph['image_digest']:
        raise ValueError('PROFILE_GRAPH_IDENTITY')
    if profile['architecture'] != graph['architecture']:
        raise ValueError('PROFILE_ARCHITECTURE')
    checks = []
    ids = set()
    for component in profile['components']:
        if component['id'] in ids:
            raise ValueError('DUPLICATE_COMPONENT')
        ids.add(component['id'])
        for field in ('role', 'representation', 'producer', 'consumers', 'conditions',
                      'scope', 'lifecycle', 'recovery', 'adapter_status', 'open_requirements'):
            if not component.get(field):
                raise ValueError('PROFILE_COMPONENT_FIELD:' + field)
        if not component.get('evidence'):
            raise ValueError('SOURCE_EVIDENCE_REQUIRED')
        for ref in component['evidence']:
            if ref != evidence(source, ref['symbol']):
                raise ValueError('EVIDENCE_REFERENCE_CHANGED:' + ref['symbol'])
            checks.append(dict(component=component['id'], symbol=ref['symbol'], status='SOURCE_REFERENCE_VERIFIED'))
        for claim in component.get('call_checks', []):
            symbol = claim['symbol']
            if symbol not in {r['symbol'] for r in component['evidence']}:
                raise ValueError('CALL_EVIDENCE_REQUIRED')
            node = source.node(source.resolve(symbol))
            calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)
                     and ast.unparse(n.func) == claim['callee']]
            matching = [n for n in calls if all(argument in [ast.unparse(a) for a in n.args]
                         for argument in claim.get('positional_contains', []))]
            if not matching:
                raise ValueError('CLAIMED_CALL_NOT_FOUND:' + symbol + ':' + claim['callee'])
            checks.append(dict(component=component['id'], symbol=symbol, callee=claim['callee'],
                               lines=[n.lineno for n in matching], status='SYNTACTIC_CALL_VERIFIED'))
    return dict(status='SOURCE_CHECKS_PASSED', checks=checks,
                semantic_correctness='REQUIRES_ENGINEERING_REVIEW', runtime_validation='NOT_RUN',
                executable=False, qualification_granted=False)
