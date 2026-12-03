"""Separate V2 runtime/semantic readiness from the Qwen reference census."""
import argparse, hashlib, json
from pathlib import Path

MODEL = 'vllm.model_executor.models.deepseek_v2.DeepseekV2ForCausalLM'
MODEL_SHA = 'f22d4458a604875fbc3fb194119519734b3f2b2460276ef2091419ed6988f1be'
NORM_SHA = 'b173bf93aa86da125c02b8e2e3b3711ae8128742b7b0a4ffb2a7232433ed6755'
MLA_SHA = '67b4479cca16fd164b33b91b2fa4f48e95f2474720e484abdf3b3897a8ea1545'
ROTARY_SHA = '7f041448559229932b804872dbb9d77a8a83c5c206e5aa52e30b58daf5cf4d38'
PRIORITIES = ('18.api_half', '22.wrong_row', '39.output_proxy')
LINEAR_SOURCE = {
    'vllm.model_executor.layers.linear': '10b1ebae493158ca1074aef37a9f466f4e8e536c5a71d91c5b66062095ce3a44',
    'vllm_ascend.ops.linear': '24580cd816b38d968855b8ed35bbaa04f5a9c0bfb168c0af950739855bee6b95',
}
LINEAR_CLASSES = {module + '.' + prefix + name: sha
                  for module, prefix, sha in
                  [('vllm.model_executor.layers.linear', '', LINEAR_SOURCE['vllm.model_executor.layers.linear']),
                   ('vllm_ascend.ops.linear', 'Ascend', LINEAR_SOURCE['vllm_ascend.ops.linear'])]
                  for name in ('ColumnParallelLinear', 'RowParallelLinear', 'ReplicatedLinear',
                               'MergedColumnParallelLinear', 'QKVParallelLinear')}


def flag(record, name, expected):
    v = record.get(name, {})
    return v.get('present') is True and 'value' in v and type(v['value']) is type(expected) and v['value'] == expected


def rank_plan(row):
    inv = row['inventory']; runtime = inv.get('runtime', {})
    reasons = []
    if inv.get('model_class') != MODEL: reasons.append('ACTUAL_V2_MODEL_REQUIRED')
    identity = row['identity']
    if identity.get('tp') != 2 or identity.get('eager') is not True: reasons.append('TP2_EAGER_REQUIRED')
    if runtime.get('runner_class') != 'vllm_ascend.worker.model_runner_v1.NPUModelRunner':
        reasons.append('ACTUAL_ASCEND_RUNNER_REQUIRED')
    flags = runtime.get('runner_flags', {})
    for key, expected in dict(use_async_scheduling=False, speculative_config=None,
                              supports_mm_inputs=False, uses_mrope=False, enable_prompt_embeds=False).items():
        if not flag(flags, key, expected): reasons.append('RUNTIME_FLAG_UNPROVEN:' + key)
    if runtime.get('sources', {}).get('vllm.model_executor.models.deepseek_v2', {}).get('sha256') != MODEL_SHA:
        reasons.append('V2_MODEL_SOURCE_UNPROVEN')
    implementations = inv['implementations']
    modules = inv['modules']
    norms = [m for m in modules if m['type'].rsplit('.', 1)[-1] in ('AscendRMSNorm', 'AscendGemmaRMSNorm')]
    mla = [m for m in modules if m.get('objects', {}).get('impl', '').rsplit('.', 1)[-1] == 'AscendMLAImpl']
    # Known LinearBase subclasses are only candidates; install still validates
    # the live type, layout and actual consumers. Do not infer them from layer numbers.
    linears = [m for m in modules if m['type'] in LINEAR_CLASSES]
    output = []
    for name in PRIORITIES:
        why = list(reasons); targets = []
        if name == '18.api_half':
            targets = [m['path'] for m in norms]
            if not norms: why.append('NO_OBSERVED_NORM')
            if any(implementations.get(m['type'], {}).get('sha256') != NORM_SHA for m in norms):
                why.append('NORM_SOURCE_UNPROVEN')
        else:
            if not mla: why.append('NO_OBSERVED_MLA')
            if any(implementations.get(m['objects']['impl'], {}).get('sha256') != MLA_SHA for m in mla):
                why.append('MLA_SOURCE_UNPROVEN')
            if name == '22.wrong_row':
                targets = [m['path'] for m in mla]
                for m in mla:
                    f = m.get('implementation_flags', {})
                    if not (flag(f, 'use_mla_rope', True) and flag(f, 'fa_quant_layer', False)
                            and flag(f, 'speculative_config', None)):
                        why.append('MLA_VARIANT_UNPROVEN:' + m['path'])
                if runtime.get('sources', {}).get('vllm_ascend.ops.rotary_embedding', {}).get('sha256') != ROTARY_SHA:
                    why.append('ROTARY_SOURCE_UNPROVEN')
            else:
                targets = [m['path'] for m in linears]
                if not linears: why.append('NO_OBSERVED_LINEAR_CANDIDATE')
                if any(implementations.get(m['type'], {}).get('sha256') != LINEAR_CLASSES[m['type']]
                       for m in linears):
                    why.append('LINEAR_SOURCE_UNPROVEN')
        output.append(dict(mechanism=name, rank=row['rank'], actual_targets=targets,
                           status='DEVELOPMENT_CANDIDATE' if not why else 'NEEDS_ADAPTATION',
                           reasons=sorted(set(why)), qualification_granted=False))
    return output


def plan(rows, requested=None):
    if requested is not None and (type(requested) is not list or not requested
            or len(set(requested)) != len(requested) or any(n not in PRIORITIES for n in requested)):
        raise ValueError('V2_EXPLICIT_PRIORITY_SUBSET_REQUIRED')
    if len(rows) != 2 or sorted(r.get('rank', -1) for r in rows) != [0, 1]:
        raise ValueError('V2_TWO_RANK_SURVEY_REQUIRED')
    for row in rows:
        if any(row.get(k) is not False for k in ('authority_installed', 'permits_installed', 'injection_performed', 'model_tensors_read')):
            raise ValueError('V2_READONLY_PROOF_REQUIRED')
    items = [x for row in rows for x in rank_plan(row)]
    approved = []
    for name in PRIORITIES:
        pair = [x for x in items if x['mechanism'] == name]
        if all(x['status'] == 'DEVELOPMENT_CANDIDATE' for x in pair) and pair[0]['actual_targets'] == pair[1]['actual_targets']:
            approved.append(name)
        elif pair[0]['actual_targets'] != pair[1]['actual_targets']:
            for x in pair:
                x['status'] = 'NEEDS_ADAPTATION'; x['reasons'].append('RANK_TARGET_CENSUS_DIFFERS')
    result = dict(schema='dcat.v2.development.plan.v1', items=items,
                approved_development_mechanisms=[n for n in approved if requested is None or n in requested],
                qualification_granted=False, registration_created=False,
                note='Only static readiness. Live product gates, EP-off check, actual consumers, effects and recovery remain mandatory. No Qwen registration is reused.')
    if requested is not None: result['requested_development_mechanisms'] = requested
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--survey',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mechanism', action='append', choices=PRIORITIES);a=p.parse_args()
    raw=a.survey.read_bytes();result=plan(json.loads(raw),a.mechanism);result['survey_sha256']=hashlib.sha256(raw).hexdigest()
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(approved=result['approved_development_mechanisms'])))
