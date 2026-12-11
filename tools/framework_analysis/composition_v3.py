"""Join S2 semantic contracts to reviewed, SHA-bound architecture graph edges.

Graph edges establish syntax, not semantics. The developer's wiring review
must explicitly close consumer coverage, sharing, binding and restoration.
Missing analysis raises rather than becoming a fabricated negative prediction.
This compiler never binds a Worker object or grants qualification.
"""
import hashlib
import json

CONDITIONS = ('component_protocol', 'producer_consumer', 'sharing',
              'unique_boundary', 'lifecycle_recovery')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def refs_valid(refs, source_files):
    return bool(refs) and all(r.get('path') in source_files and
        r.get('sha256') == source_files[r['path']] for r in refs)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def compile_facts(contract, graph, specifications, review):
    """Inputs are fixed graph/spec values and a source-reviewed semantic join.

    A review is immutable by digest, and keyed by contract + model + image.
    No model name or class-name heuristic sets any condition to MATCHED.
    """
    require(review['contract'] == contract['id'], 'V3_REVIEW_CONTRACT')
    require(review['graph_sha256'] == digest(graph), 'V3_REVIEW_GRAPH_CHANGED')
    require(review['specifications_sha256'] == digest(specifications), 'V3_REVIEW_S2_CHANGED')
    require(review['implementation'] == graph['root'], 'V3_MODEL_CORRESPONDENCE')
    require(review['image_digest'] == graph['image_digest'], 'V3_IMAGE_CORRESPONDENCE')
    source_files = dict(graph['source_files'])
    specs = {s['component']: s for s in specifications
             if s['image_digest'] == graph['image_digest']}
    for s in specs.values():
        for ref in s['source_evidence']:
            previous = source_files.setdefault(ref['path'], ref['sha256'])
            require(previous == ref['sha256'], 'V3_SOURCE_IDENTITY_CONFLICT')
    facts = dict(public_name=contract['public_name'], internal_name=contract['internal_name'],
        composition_patterns=contract['composition_patterns'], conditions={},
        unresolved_dynamic_branches=review.get('unresolved_dynamic_branches', []))
    conditions = facts['conditions']
    # An evidenced impossibility applies to every condition, with the same
    # explicit cause. Incomplete source analysis cannot use this shortcut.
    exclusion = review.get('exclusion')
    if exclusion:
        require(exclusion.get('state') in ('ABSENT', 'INCOMPATIBLE', 'ADAPTER_MISSING'), 'V3_EXCLUSION_STATE')
        require(exclusion.get('reason') and exclusion.get('decisive_fact'), 'V3_EXCLUSION_REASON')
        require(refs_valid(exclusion.get('evidence', []), source_files), 'V3_EXCLUSION_SOURCE')
        for key in CONDITIONS:
            conditions[key] = dict(exclusion)
        return facts
    required = contract['boundary_types']
    require(required and set(required) <= set(review['boundaries']), 'V3_REQUIRED_BOUNDARY_MISSING')
    calls = {c['id']: c for c in graph['calls']}
    flow_keys = {(f['producer'], f['consumer'], f['variable']) for f in graph['data_flow']}
    citations = []
    for boundary in required:
        item = review['boundaries'][boundary]
        component = item['component']
        require(component in specs, 'V3_S2_COMPONENT_MISSING:' + component)
        spec = specs[component]
        require(all(spec.get(k) for k in ('boundary', 'producer', 'consumers', 'binding', 'recovery')), 'V3_S2_INCOMPLETE')
        require(item.get('component_entry') == spec['boundary'], 'V3_COMPONENT_ENTRY_MISMATCH')
        require(refs_valid(item.get('evidence', []), source_files), 'V3_WIRING_SOURCE')
        producer = calls.get(item.get('producer_call'))
        require(producer is not None, 'V3_PRODUCER_NOT_IN_GRAPH')
        consumers = item.get('consumer_calls', [])
        require(consumers and len(set(consumers)) == len(consumers) and
                all(c in calls for c in consumers), 'V3_CONSUMER_NOT_IN_GRAPH')
        # Each configured S2 consumer must be joined or explicitly excluded by
        # a cited, resolved configuration predicate; no silent subset joins.
        mapped = item.get('consumer_mapping', [])
        require(len(mapped) == len(spec['consumers']) and
                {m['spec_consumer'] for m in mapped} == set(spec['consumers']), 'V3_CONSUMER_COVERAGE')
        joined = set()
        for mapping in mapped:
            selected = mapping.get('calls', [])
            if selected:
                require(set(selected) <= set(consumers), 'V3_CONSUMER_MAPPING_FOREIGN')
                joined.update(selected)
            else:
                exclusion = mapping.get('excluded_by', {})
                require(exclusion.get('selector') and 'value' in exclusion and exclusion.get('reason') and
                        refs_valid(exclusion.get('evidence', []), source_files), 'V3_CONSUMER_BRANCH_UNPROVEN')
        require(joined == set(consumers), 'V3_UNMAPPED_CONSUMER')
        for consumer in consumers:
            edges = [e for e in item.get('edges', []) if e['consumer'] == consumer]
            require(edges, 'V3_CONSUMER_EDGE_MISSING')
            for edge in edges:
                require(edge['producer'] == producer['id'], 'V3_EDGE_PRODUCER')
                if edge.get('kind') == 'LEXICAL_VALUE_FLOW':
                    require((edge['producer'], consumer, edge['variable']) in flow_keys, 'V3_EDGE_NOT_IN_GRAPH')
                else:
                    require(edge.get('kind') == 'REVIEWED_INTERPROCEDURAL_JOIN' and
                            edge.get('argument_mapping') and edge.get('reason') and
                            refs_valid(edge.get('evidence', []), source_files), 'V3_INTERPROCEDURAL_JOIN_UNPROVEN')
        citations.extend(spec['source_evidence'] + item['evidence'] + [producer['source']])
        citations.extend(calls[c]['source'] for c in consumers)
    for key in CONDITIONS:
        proof = review.get('condition_reviews', {}).get(key, {})
        require(proof.get('reason') and refs_valid(proof.get('evidence', []), source_files), 'V3_CONDITION_ANALYSIS_MISSING:' + key)
        state = proof.get('state')
        require(state in ('MATCHED', 'ABSENT', 'INCOMPATIBLE', 'ADAPTER_MISSING', 'UNKNOWN'), 'V3_CONDITION_STATE')
        if key == 'sharing':
            require(proof.get('storage_owners') and proof.get('alias_policy'), 'V3_STORAGE_OWNERSHIP_MISSING')
        if key == 'unique_boundary':
            require(proof.get('binding_phase') and proof.get('target_identity_rule'), 'V3_BINDING_RULE_MISSING')
        if key == 'lifecycle_recovery':
            require(proof.get('lifetime') and proof.get('recovery_action') and proof.get('recovery_owner'), 'V3_RECOVERY_MAPPING_MISSING')
        conditions[key] = dict(proof, evidence=proof['evidence'] + citations)
    return facts


def compile_prediction(contract, graph, specifications, review, adapters, predict):
    facts = compile_facts(contract, graph, specifications, review)
    result = predict(facts, adapters, fidelity=contract['fidelity'])
    return dict(result, contract_id=contract['id'], boundary_types=contract['boundary_types'],
        inputs_sha256=dict(graph=digest(graph), specifications=digest(specifications),
                          contract=digest(contract), review=digest(review)))
