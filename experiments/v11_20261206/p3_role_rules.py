"""Offline role-table prototype. Candidates never authorize installation.

The compatibility view checks recorded c22 target parity. The discovery view
uses observed operators for quantization and keeps missing layers explicit.
Neither view changes the fixed P1/P2 wheel or its live SemanticTargets.
"""
from collections import defaultdict
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Rule:
    family: str
    roots: str = 'layers'
    slots: tuple = ()
    fallback_types: tuple = ()
    proxy_difference: str = ''


RULES = {
    'decoder.mlp_output': Rule('slots', slots=('mlp',)),
    'decoder.generic_activation': Rule('slots', slots=('input_layernorm', 'post_attention_layernorm', 'mlp', 'self_attn|linear_attn')),
    'decoder.input_and_post_attention_norm': Rule('slots', slots=('input_layernorm', 'post_attention_layernorm'),
        fallback_types=('GroupedGemmaRMSNorm',), proxy_difference='Gated residual normalization; not decoder input/post-attention norm.'),
    'decoder.input_and_post_attention_norm.last_four_comparison': Rule('slots', 'last_four', ('input_layernorm', 'post_attention_layernorm')),
    'decoder.swiglu_output': Rule('slots', slots=('mlp.act_fn',), fallback_types=('SiluAndMul', 'AscendSiluAndMul'),
        proxy_difference='Dense/shared expert activation only; does not cover fused routed experts.'),
    'decoder.lm_head': Rule('suffix', slots=('.lm_head',)),
    'decoder.logits': Rule('suffix', slots=('.lm_head',)),
    'decoder.dynamic_quant_projection': Rule('quant'),
    'decoder.local_column_projection': Rule('quant_column'),
    'decoder.native_residual_projection': Rule('native_geometry'),
    'decoder.final_mlp_output_projection.last_valid_token': Rule('slots', 'last', ('mlp.down_proj',)),
    'attention.output_projection': Rule('slots', 'attention', ('o_proj',)),
    'attention.full_attention_backend': Rule('slots', 'attention', ('attn',)),
    'attention.new_key_all_layers': Rule('slots', 'attention', ('attn',)),
    'attention.rope': Rule('slots', 'attention', ('rotary_emb',)),
    'vision.patch_conv3d': Rule('absolute', slots=('visual.patch_embed.proj',)),
    'sampler.exponential_noise': Rule('interface', slots=('@runner.sampler',)),
    'tp.collective_buffers': Rule('interface', slots=('@tp',)),
}


def tensors(value):
    if isinstance(value, dict):
        if 'storage_id' in value:
            yield value
        else:
            for child in value.values():
                yield from tensors(child)
    elif isinstance(value, list):
        for child in value:
            yield from tensors(child)


def tensor_key(t):
    return (t['storage_id'], tuple(t.get('shape', ())), tuple(t.get('stride', ())), t.get('offset'), t.get('dtype'))


def observe(events):
    """Frame-local exact-view relationships only; not a Consumption receipt."""
    from fault_injection.b3.daily_consumers import known
    facts = defaultdict(lambda: dict(calls=0, output_shapes=set(), operators=set(), readers=set(), quant_pairs=0))
    pending, dq_outputs = {}, {}
    previous = None
    for e in sorted(events, key=lambda x: x['sequence']):
        frame = e.get('frame')
        if frame != previous:
            pending.clear(); dq_outputs.clear(); previous = frame
        if e['kind'] == 'module_output':
            site = e['site']; facts[site]['calls'] += 1
            for t in tensors(e.get('outputs')):
                facts[site]['output_shapes'].add(tuple(t.get('shape', ())))
                pending.setdefault(tensor_key(t), set()).add(site)
        if e['kind'] != 'operator':
            continue
        name = e['name']; stack = e.get('module_stack', [])
        site = stack[-1] if stack else None
        if site is not None:
            facts[site]['operators'].add(name)
        inputs = {tensor_key(t) for t in tensors(e.get('inputs'))}
        if known(name):
            for key in inputs:
                for producer in pending.get(key, ()):
                    facts[producer]['readers'].add(name)
        if name == 'npu::npu_dynamic_quant' and site is not None:
            for t in tensors(e.get('outputs')):
                dq_outputs[tensor_key(t)] = site
        if name == 'npu::npu_quant_matmul' and site is not None:
            if any(dq_outputs.get(key) == site for key in inputs):
                facts[site]['quant_pairs'] += 1
        # A write to a view invalidates an older module-output observation.
        if any(a.get('write_alias') for a in e.get('arguments', [])):
            for key in inputs:
                pending.pop(key, None); dq_outputs.pop(key, None)
    return {site: {k: sorted(v) if isinstance(v, set) else v for k, v in f.items()} for site, f in facts.items()}


class RuleMatcher:
    def __init__(self, inventory, observations=None, compatibility=False):
        self.modules = inventory['modules']
        self.by_path = {m['path']: m for m in self.modules}
        if len(self.by_path) != len(self.modules):
            raise ValueError('ROLE_DUPLICATE_PATH')
        self.layers = [m['path'] for m in self.modules if re.search(r'\.layers\.\d+$', m['path'])]
        self.attention = [p + '.self_attn' for p in self.layers if p + '.self_attn' in self.by_path]
        self.observations = observations or {}
        self.compatibility = compatibility

    def _paths(self, rule):
        roots = {'layers': self.layers, 'last_four': self.layers[-4:], 'last': self.layers[-1:], 'attention': self.attention}
        family = rule.family
        if family == 'slots':
            return [next((root + '.' + s for s in slot.split('|') if root + '.' + s in self.by_path), root + '.' + slot.split('|')[0])
                    for root in roots[rule.roots] for slot in rule.slots]
        if family in ('absolute', 'interface'):
            return list(rule.slots)
        if family == 'suffix':
            return [p for p in self.by_path if any(p.endswith(s) for s in rule.slots)]
        predicates = {'quant': lambda m: m['path'].rsplit('.', 1)[-1] in ('o_proj', 'out_proj', 'down_proj', 'gate_up_proj'),
                      'quant_column': lambda m: any(t.rsplit('.', 1)[-1] == 'ColumnParallelLinear' for t in m.get('mro', ())) and m['geometry'].get('gather_output') is False,
                      'native_geometry': self._native_geometry}
        select = predicates[family]
        return [m['path'] for m in self.modules if self._quant(m) and
                (select(m) if self.compatibility or family != 'quant' else True)]

    def _quant(self, module):
        if self.compatibility:
            return (module.get('quantization') or {}).get('scheme', '').rsplit('.', 1)[-1] == 'AscendW8A8DynamicLinearMethod'
        return self.observations.get(module['path'], {}).get('quant_pairs', 0) > 0

    def _native_geometry(self, module):
        parents = [p for p in self.layers if module['path'].startswith(p + '.')]
        if len(parents) != 1:
            return False
        weight = self.by_path.get(parents[0] + '.input_layernorm', {}).get('parameters', {}).get('weight') or {}
        shape = weight.get('shape', [])
        return len(shape) == 1 and type(module['geometry'].get('input_size_per_partition')) is int and module['geometry']['input_size_per_partition'] == shape[0]

    def resolve(self, spec, suggestions=()):
        if spec.role is None:
            return []
        result = self.candidates(spec.role, suggestions, fallback=False)
        if result['missing'] and self.compatibility:
            raise ValueError('ROLE_FACTS_MISSING:' + str(result['missing']))
        return [dict(path=c['path'], interface_target=True) if c['path'].startswith('@') else self.by_path[c['path']] for c in result['candidates']]

    def candidates(self, role, suggestions=(), fallback=True):
        allowed = {'role', 'path', 'reason', 'confidence', 'proxy', 'semantic_difference'}
        if any(set(s) - allowed for s in suggestions):
            raise ValueError('ROLE_JSON_CANNOT_GRANT_PASS')
        rule = RULES.get(role)
        if rule is None:
            return dict(role=role, status='UNKNOWN', reason='ROLE_RULE_MISSING', candidates=[], missing=[], injection_allowed=False)
        candidates, missing = [], []
        def add(path, reason, proxy=False, difference='', confidence='exact_attribute'):
            if any(c['path'] == path for c in candidates):
                return
            fact = self.observations.get(path, {})
            candidates.append(dict(path=path, reason=reason, proxy=proxy, semantic_difference=difference,
                confidence=confidence, observations=fact, confirmation='PENDING_BOUNDED_TRIAL', injection_allowed=False))
        paths = self._paths(rule)
        for path in paths:
            if path.startswith('@') or path in self.by_path:
                module_type = self.by_path.get(path, {}).get('type', '').lower()
                moe_proxy = path.endswith('.mlp') and 'moe' in module_type
                add(path, 'recorded semantic attribute' if rule.family not in ('quant', 'quant_column') else
                    ('legacy class parity only' if self.compatibility else 'observed DQ output consumed by QMM in same module/frame'))
                if moe_proxy:
                    candidates[-1].update(proxy=True, semantic_difference='Whole MoE block output; not a dense MLP or individual expert activation.')
            else:
                missing.append(dict(path=path, reason='ATTRIBUTE_ABSENT'))
        if fallback and missing and rule.fallback_types:
            missing_roots = {next((p for p in self.layers if m['path'].startswith(p + '.')), '') for m in missing}
            for m in self.modules:
                if any(m['path'].startswith(p + '.') for p in missing_roots if p) and any(t.rsplit('.', 1)[-1] in rule.fallback_types for t in m.get('mro', [m['type']])):
                    add(m['path'], 'module type within missing decoder layer', True, rule.proxy_difference, 'type_candidate')
        for s in suggestions:
            if s.get('role') != role:
                continue
            if s.get('path') not in self.by_path:
                missing.append(dict(path=s.get('path'), reason='JSON_PATH_NOT_IN_INVENTORY'))
                continue
            # User confidence cannot promote or confirm a target.
            add(s['path'], 'JSON candidate: ' + str(s.get('reason', '')), bool(s.get('proxy', True)),
                s.get('semantic_difference', 'User-supplied alternative; semantics require review.'), 'user_candidate')
        return dict(role=role, status='CANDIDATES' if candidates else 'NO_CANDIDATE', candidates=candidates, missing=missing,
            injection_allowed=False, qualification_granted=False, observation_is_consumption_proof=False)
