"""Offline exact-role candidates from inventory facts; no product resolver switch.

The inventory supplies module order, types, quantization and geometry. Runtime
target records supply auxiliary cache/parent facts, never the selected path list.
JSON suggestions remain unconfirmed candidates and cannot authorize injection.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import os

ROOT=Path(os.environ.get('DCAT_P3_FACTS_ROOT',str(Path(__file__).resolve().parents[2])))
DOCS=ROOT/'docs/v1.1-20261206/entry-audit-20261207'


@dataclass(frozen=True)
class TargetSpec:
    role: str | None
    rank: int
    proxy: bool = False


class RoleMatcher:
    def __init__(self, inventory):
        self.modules=inventory['modules']
        self.by_path={m['path']:m for m in self.modules}
        if len(self.by_path)!=len(self.modules):raise ValueError('ROLE_DUPLICATE_PATH')
        self.layers=[m['path'] for m in self.modules if re.search(r'\.layers\.\d+$',m['path'])]
        self.attention=[p+'.self_attn' for p in self.layers if p+'.self_attn' in self.by_path]

    def resolve(self, spec, suggestions=()):
        if any(set(x)-{'role','path','reason','confidence','proxy','semantic_difference'} for x in suggestions):
            raise ValueError('ROLE_JSON_CANNOT_GRANT_PASS')
        role=spec.role
        def selected(paths):
            if len(set(paths))!=len(paths):raise ValueError('ROLE_DUPLICATE_TARGET')
            if any(p not in self.by_path for p in paths):raise ValueError('ROLE_FACTS_MISSING')
            return [self.by_path[p] for p in paths]
        if role is None:return []
        if role in ('decoder.lm_head','decoder.logits'):
            return selected([m['path'] for m in self.modules if m['path'].endswith('.lm_head')])
        if role=='decoder.mlp_output':return selected([p+'.mlp' for p in self.layers])
        if role=='decoder.swiglu_output':return selected([p+'.mlp.act_fn' for p in self.layers])
        if role=='decoder.input_and_post_attention_norm':
            return selected([p+'.'+slot for p in self.layers for slot in ('input_layernorm','post_attention_layernorm')])
        if role=='decoder.generic_activation':
            return selected([p+'.'+slot for p in self.layers for slot in ('input_layernorm','post_attention_layernorm','mlp',
                'self_attn' if p+'.self_attn' in self.by_path else 'linear_attn')])
        if role=='decoder.final_mlp_output_projection.last_valid_token':return selected([self.layers[-1]+'.mlp.down_proj'])
        if role=='attention.output_projection':return selected([p+'.o_proj' for p in self.attention])
        if role in ('attention.full_attention_backend','attention.new_key_all_layers'):return selected([p+'.attn' for p in self.attention])
        if role=='attention.rope':return selected([p+'.rotary_emb' for p in self.attention])
        if role=='vision.patch_conv3d':return selected(['visual.patch_embed.proj'])
        if role in ('sampler.exponential_noise','tp.collective_buffers'):
            return [dict(path='@runner.sampler' if role.startswith('sampler') else '@tp', interface_target=True)]
        if role in ('decoder.dynamic_quant_projection','decoder.local_column_projection'):
            selected_modules=[]
            for m in self.modules:
                q=m.get('quantization') or {}
                if q.get('scheme','').rsplit('.',1)[-1]!='AscendW8A8DynamicLinearMethod':continue
                if role=='decoder.dynamic_quant_projection':
                    good=m['path'].rsplit('.',1)[-1] in ('o_proj','out_proj','down_proj','gate_up_proj')
                else:
                    good=any(t.rsplit('.',1)[-1]=='ColumnParallelLinear' for t in m['mro']) and m['geometry'].get('gather_output') is False
                if good:selected_modules.append(m)
            return selected_modules
        return dict(status='UNKNOWN',reason='ROLE_IMPLEMENTATION_MISSING',suggestions=list(suggestions),injection_allowed=False)


def descriptor(module, auxiliary):
    if module.get('interface_target'):
        if module['path'] not in auxiliary:raise ValueError('ROLE_INTERFACE_FACTS_MISSING')
        return auxiliary[module['path']]
    f=module['forward'];weight=module['parameters'].get('weight')
    result=dict(name=module['path'],type=module['type'],forward_qualname=f['qualname'],source_path=f['source_path'],source_sha256=f['source_sha256'],
        weight_shape=None if weight is None else weight['shape'],weight_dtype=None if weight is None else weight['dtype'])
    actual=module.get('active_forward') or module.get('forward_oot')
    if actual and actual.get('qualname'):
        result['actual_forward']={k:actual[k] for k in ('qualname','source_path','source_sha256')}
    # These are facts already recorded at a real site, not predicted layouts.
    for k in ('fused_parent','rotary_cache','key_cache'):
        if k in auxiliary.get(module['path'],{}):result[k]=auxiliary[module['path']][k]
    return result


def compare():
    from fault_injection.b3.recipes import RECIPES
    bootstrap=ROOT/'.codex-tmp/contracts-evidence/ca63-regression-r1-w01-originals/ca63-regression-r1-w01/bootstrap.json'
    inventory=ROOT/'.codex-tmp/contracts-evidence/ca03-readonly-w03/survey-before.json'
    baseline=DOCS/'a2-component-model-20261209/target-specs-baseline.json'
    b=json.loads(baseline.read_bytes());original=json.loads(bootstrap.read_bytes());survey=json.loads(inventory.read_bytes())
    result=[]
    for rank in original['ranks']:
        number=rank['rank'];records=rank['value']['recipes']
        source=next(r['model_capabilities'] for r in survey['ranks'] if r['rank']==number)
        matcher=RoleMatcher(source);aux={}
        for rec in records.values():
            for t in rec.get('targets',[]):aux.setdefault(t['name'],{}).update(t)
        for expected in [x for x in b['rows'] if x['rank']==number]:
            name=expected['internal_name'];record=records[name]
            # Four Native entries in this bootstrap have no target declaration;
            # retain that absence, not an invented empty live target approval.
            role=RECIPES[name]['scope'] if 'recipe' in record else None
            actual=[descriptor(m,aux) for m in matcher.resolve(TargetSpec(role,number))]
            targets=b['target_sets'][expected['target_set_sha256']]
            fields=dict(targets=actual==targets,role=role==expected['target_spec']['exact_role_priority_0'],
                        rejection=record.get('reason',record.get('error'))==expected['original_rejection'])
            result.append(dict(rank=number,public_name=expected['public_name'],internal_name=name,
                status='PASS' if all(fields.values()) else 'DIFFERENT',fields=fields,target_count=len(actual),
                actual_sha256=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest(),
                expected_sha256=expected['target_set_sha256'],role=role,
                missing_live_target_declaration=role is None,original_rejection=expected['original_rejection'],
                differences=[] if actual==targets else [dict(actual=a,expected=e) for a,e in zip(actual,targets) if a!=e][:2]))
    return dict(schema='dcat.offline-role-equivalence.v1',status='PASS' if all(x['status']=='PASS' for x in result) else 'DIFFERENT',
        inputs={str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in (bootstrap,inventory,baseline)},
        rows=result,public_names=len({r['public_name'] for r in result}),internal_recipes=len({r['internal_name'] for r in result}),
        resolver_source='independent readonly inventory module tree; no target-list lookup for selection',
        limitation='Four Native declarations were absent at bootstrap; their rejection/absence is compared, not live target geometry. Cached auxiliary facts are retained, not re-proven.',
        product_resolver_switched=False,injection_allowed=False,qualification_granted=False)


if __name__=='__main__':
    r=compare();p=DOCS/'b-role-equivalence-20261209.json';p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=r['status'],public=r['public_names'],recipes=r['internal_recipes'],differences=[x['internal_name'] for x in r['rows'] if x['status']!='PASS'])))
