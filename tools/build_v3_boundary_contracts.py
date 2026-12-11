"""Expand the fixed 65-name catalogue into 67 explicit boundary contracts."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs/v1.1-20261206/entry-audit-20261207'
BOUNDARIES={
    'weight':('weight_storage','matrix_weight_reader'),
    'transient':('module_output','numeric_output_consumer'),
    'input':('module_input','matrix_input_reader'),
    'quant':('dq_production','qmm_consumption'),
    'rope':('rotary_qk','attention_qk_consumer'),
    'kv':('kv_write','kv_storage','attention_cache_reader'),
    'alias':('attention_output_write','natural_base_reader'),
    'vision':('vision_convolution','vision_output_consumer'),
    'matmul':('lm_head_matrix_multiply','logits_sampler'),
    'native_input':('native_operand_region','qmm_consumption'),
    'sampling':('sampling_noise','sampler_consumer'),
    'native_attention':('native_attention_destination','attention_output_consumer'),
    'attention':('attention_output','attention_output_consumer'),
    'communication':('data_collective','collective_buffer_consumer','all_worker_control'),
    'native_kv':('native_kv_region','attention_cache_reader'),
    'logits':('logits_output','logits_sampler'),
}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main(product):
    product=Path(product).resolve();sys.path.insert(0,str(product))
    from fault_injection.b3.recipes import recipe
    from fault_injection.b3.composition_gate import patterns_for_role
    from fault_injection.b3.role_profiles import PROFILES
    source=DOC/'p3-base65-catalogue-20261210.json'
    catalogue=json.loads(source.read_bytes());rows=[]
    for row in catalogue['entries']:
        contract_ref=row['contract'];path=ROOT/contract_ref['path']
        assert sha(path)==contract_ref['sha256'],'CONTRACT_SOURCE_CHANGED'
        definition,_=recipe(row['internal_name'])
        assert definition['scope']==row['component_role']
        if isinstance(row['handler'],dict):
            from dataclasses import asdict
            from fault_injection.b3.recipes import GENERIC
            assert definition['handler']=='generic'
            assert asdict(GENERIC[row['internal_name']])==row['handler'],'GENERIC_RECIPE_IDENTITY'
        else:assert definition['handler']==row['handler']
        boundaries=list(BOUNDARIES[definition['kind']])
        if definition['kind']=='quant' and definition['handler'] in ('requant_output','accumulation_range'):
            boundaries=['qmm_output','numeric_output_consumer']
        rows.append(dict(id=row['internal_name'],public_name=row['public_name'],internal_name=row['internal_name'],
            row=row['row'],role=row['component_role'],kind=definition['kind'],handler=definition['handler'],
            boundary_types=boundaries,composition_patterns=patterns_for_role(definition['scope']),
            selection=PROFILES.get(definition['scope']),
            fidelity=row['fidelity'],required_conditions=row['required_conditions'],contract=contract_ref,
            recipe_sha256=sha(product/'fault_injection/b3/recipes.py')))
    assert len({r['internal_name'] for r in rows})==len(rows)
    value=dict(schema='dcat.predictor-v3.boundary-contracts.v1',public_names=len({r['public_name'] for r in rows}),
        variants=len(rows),catalogue_sha256=sha(source),contracts=rows,
        qualification_granted=False,source_coverage='Existing catalogue only; no absent row is invented.')
    output=DOC/'weekend-20261211/boundary-contracts-v3.json'
    output.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(path=str(output),sha256=sha(output),public_names=value['public_names'],variants=len(rows))))


if __name__=='__main__':main(sys.argv[1])
