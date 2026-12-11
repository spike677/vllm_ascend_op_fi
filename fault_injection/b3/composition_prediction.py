"""Prospective prediction using exactly the live composition admission function.

Incomplete analysis is an error, not a negative prediction or a dynamic branch.
This module does not bind objects or grant injection/qualification.
"""
import re
from .composition_gate import CONDITIONS, assess

NEGATIVE = {'ABSENT', 'INCOMPATIBLE', 'ADAPTER_MISSING'}

def references(refs):
    return bool(refs) and all(isinstance(r, dict) and r.get('path') and
        re.fullmatch('[0-9a-f]{64}', r.get('sha256', '')) for r in refs)

def branch(b):
    if not isinstance(b, dict) or not all(b.get(k) for k in ('selector', 'source', 'alternatives', 'conditions')):
        raise ValueError('PREDICTION_DYNAMIC_BRANCH_INCOMPLETE')
    if not references([b['source']]) or not b['source'].get('line') or len(b['alternatives']) < 2:
        raise ValueError('PREDICTION_DYNAMIC_BRANCH_SOURCE_REQUIRED')
    if not set(b['conditions']) <= set(CONDITIONS):
        raise ValueError('PREDICTION_DYNAMIC_BRANCH_CONDITION')
    if len({a['value'] for a in b['alternatives']}) != len(b['alternatives']):
        raise ValueError('PREDICTION_DYNAMIC_BRANCH_DUPLICATE')
    if any(a.get('result') not in ('EXPECTED_OPEN', 'EXPECTED_CLOSED') or not a.get('reason') for a in b['alternatives']):
        raise ValueError('PREDICTION_DYNAMIC_BRANCH_ALTERNATIVES')

def predict(facts, adapters, *, fidelity):
    dynamic=facts.get('unresolved_dynamic_branches', [])
    for b in dynamic: branch(b)
    covered={c for b in dynamic for c in b['conditions']}
    negatives=[]; uncertainty=[]; citations=[]
    for c in CONDITIONS:
        proof=facts.get('conditions', {}).get(c, {})
        state=proof.get('state')
        if state == 'MATCHED':
            if not references(proof.get('evidence')): raise ValueError('PREDICTION_POSITIVE_WITHOUT_EVIDENCE:'+c)
        elif state in NEGATIVE:
            if not proof.get('reason') or not references(proof.get('evidence')):
                raise ValueError('PREDICTION_NEGATIVE_WITHOUT_EVIDENCE:'+c)
            negatives.append(dict(condition=c, state=state, reason=proof['reason']))
        elif state == 'UNKNOWN' and c in covered:
            uncertainty.append(c)
        else:
            raise ValueError('PREDICTION_ANALYSIS_INCOMPLETE:'+c)
        citations.extend(proof.get('evidence', []))
    if facts.get('unconfirmed_correspondence'):
        raise ValueError('PREDICTION_MODEL_CORRESPONDENCE_INCOMPLETE')
    gate=assess(facts, adapters)
    # An absent adapter pattern must have an explicit, cited negative proof.
    if any(m.startswith(('UNDECLARED_COMPOSITION:', 'COMPOSITION_PATTERN_')) for m in gate['missing']) and not negatives:
        raise ValueError('PREDICTION_ADAPTER_ANALYSIS_INCOMPLETE')
    if negatives:
        state='EXPECTED_CLOSED'
    elif uncertainty:
        state='DYNAMIC_BRANCH'
    elif gate['eligible_for_role_trial']:
        state='EXPECTED_OPEN'
    else:
        raise ValueError('PREDICTION_GATE_DISAGREEMENT:'+repr(gate['missing']))
    confidence='LOW' if uncertainty else ('HIGH' if all(p.get('confidence')=='HIGH' for p in facts['conditions'].values()) else 'MEDIUM')
    return dict(state=state, confidence=confidence, fidelity=fidelity,
        conditions=facts['conditions'], reasons=negatives, branches=dynamic,
        source_evidence=citations, static_gate=gate,
        runtime_requirement='Actual objects, selected callables, all consumers/ranks and recovery must pass before enabling.',
        open=False, qualification_granted=False)
