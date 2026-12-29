"""Component-based static candidates, never runtime or qualification claims."""
from collections import Counter


def predict(graph, catalogue, adapter_registry, image_digest):
    rules=adapter_registry['images'].get(image_digest)
    classes={c['symbol']:c for c in graph.get('classes',[])}
    rows=[]
    for item in catalogue['entries']:
        role=item['component_role']; rule=(rules or {}).get('roles',{}).get(role)
        matches=[]
        for name,declaration in (rule or {}).get('implementations',{}).items():
            observed=classes.get(name)
            if observed and observed['sha256']==declaration['sha256']:
                matches.append(dict(implementation=name,path=observed['path'],sha256=observed['sha256']))
        if rules is None:state='FRAMEWORK_PROFILE_REQUIRED'
        elif rule is None:state='COMPONENT_ADAPTER_REQUIRED'
        elif matches:state='COMPONENT_CANDIDATE_ROLE_AND_BOUNDARY_REVIEW_REQUIRED'
        else:state='COMPONENT_UNRESOLVED_OR_ADAPTER_REQUIRED'
        rows.append(dict(row=item['row'],public_name=item['public_name'],internal_name=item['internal_name'],
            component_role=role,prediction=state,matched_components=matches,fidelity=item['fidelity'],
            conditions=item['required_conditions'],qualification_granted=False,
            missing_proof=['Selected configuration and patch activation','Semantic role and unique injection boundary',
                          'Representation, actual consumer join and lifecycle','All-worker binding and recovery']))
    return dict(schema='dcat.component-support-prediction.v2',implementation=graph['root'],
        image_digest=image_digest,variants=rows,counts=dict(Counter(r['prediction'] for r in rows)),
        counts_unit='contract_association',contract_associations=len(rows),
        unique_public_names=len({r['public_name'] for r in rows}),
        name_associations={name:[dict(row=r['row'],internal_name=r['internal_name'],fidelity=r['fidelity'])
            for r in rows if r['public_name']==name] for name in sorted({r['public_name'] for r in rows})},
        rows=[dict(row=n,variants=[x['public_name'] for x in rows if x['row']==n],
                   status='SEE_VARIANTS' if any(x['row']==n for x in rows) else 'NO_NAMED_RECIPE_NOT_PROOF_OF_ABSENCE')
              for n in range(1,42)],qualification_granted=False,source_only=True,
        scope='Candidate discovery only; graph class presence does not establish semantic-role compatibility.')
