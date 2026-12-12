"""Temporary composition experiment. Does not alter provider guards or installed files."""
import os,json,hashlib
from pathlib import Path

def verify(mode,plan,config,image):
    if mode not in ('--blue-force-trial','--blue-holdout') or plan['mode']!=mode:
        raise ValueError('EXPLICIT_BLUE_STARTUP_REQUIRED')
    if config!=plan['config_sha256'] or image!=plan['image']:raise ValueError('COMBINATION_CHANGED')
    rows=plan['rows']
    if len(set(x['internal_name'] for x in rows))!=len(rows):raise ValueError('DUPLICATE_EXPERIMENT')
    if mode=='--blue-force-trial':
        if len(rows)<10 or any(r['state']!='EXPECTED_CLOSED' for r in rows):raise ValueError('DIAGNOSTIC_SAMPLE_REQUIRED')
    elif len(rows)!=67:raise ValueError('V4_COVERAGE_REQUIRED')

def setup(mode):
    from fault_injection.b3 import component_registry as c
    plan=json.loads(Path('/evidence/plan.json').read_bytes())
    verify(mode,plan,hashlib.sha256(Path('/model/config.json').read_bytes()).hexdigest(),os.environ['DCAT_IMAGE_DIGEST'])
    roles={r['role'] for r in plan['rows']}
    names={r['internal_name'] for r in plan['rows']}
    if plan.get('model')=='qwen3':
        assert mode=='--blue-holdout'
        from fia_reader import observe
        observe()
    class Lab(c.ComponentRegistry):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if mode!='--blue-holdout':return
            import copy
            self.rules=copy.deepcopy(self.rules)
            path='vllm/model_executor/models/qwen2.py'
            digest=plan['source'][path]
            self.rules['sources'][path]=digest
            if plan.get('model')=='qwen3':
                q3='vllm/model_executor/models/qwen3.py'
                self.rules['sources'][q3]=plan['source'][q3]
                assert c.qualified(type(self.model))=='vllm.model_executor.models.qwen3.Qwen3ForCausalLM'
                self.source(type(self.model),expected=plan['source'][q3])
                for role in ('decoder.mlp_output','decoder.generic_activation'):
                    self.rules['roles'][role]['implementations']['vllm.model_executor.models.qwen2.Qwen2MLP']=dict(sha256=digest)
                self.rules['roles']['decoder.generic_activation']['implementations']['vllm.model_executor.models.qwen3.Qwen3Attention']=dict(sha256=plan['source'][q3])
                return
            assert c.qualified(type(self.model))=='vllm.model_executor.models.qwen2.Qwen2ForCausalLM'
            self.source(type(self.model),expected=digest)
            for role,classes in [('decoder.mlp_output',['Qwen2MLP']),('decoder.generic_activation',['Qwen2Attention','Qwen2MLP'])]:
                for cls in classes:
                    self.rules['roles'][role]['implementations']['vllm.model_executor.models.qwen2.'+cls]=dict(sha256=digest)
        def role(self,name,*,internal_name=None):
            if name not in roles or (internal_name and internal_name not in names):
                raise ValueError('OUTSIDE_BLUE_TRIAL')
            base=self.rules['roles'][name]
            if mode=='--blue-holdout':
                # Independent live resolution: never use the frozen state to determine eligibility.
                from fault_injection.b3 import paged_kv_protocol, head_protocol, native_kv_protocol
                if name=='attention.new_key_all_layers' or name=='attention.full_attention_backend':
                    paged_kv_protocol.check(self,self.model.model)
                    if internal_name=='b3.row41.kv_tail_corruption':native_kv_protocol.check(self,self.model.model)
                if name in ('decoder.logits','decoder.lm_head'):head_protocol.check(self,self.model,self.runner)
                if name=='attention.output_projection':
                    import torch
                    if any(layer.self_attn.o_proj.weight.dtype!=torch.int8 for layer in self.model.model.layers):
                        raise ValueError('B3_WEIGHT_LAYOUT')
            return base
        def selection_scope(self,role):return None
        def bind(self,role,obj):
            if mode=='--blue-force-trial':
                return dict(type=c.qualified(type(obj)),source_review='DIAGNOSTIC_ONLY',qualification_granted=False)
            return super().bind(role,obj)
        def preflight(self,definition,pairs):
            if definition['name'] not in names:raise ValueError('OUTSIDE_BLUE_TRIAL')
            if mode=='--blue-force-trial':
                return dict(eligible_for_role_trial=True,diagnostic_only=True,qualification_granted=False,runtime_requirements=[])
            return super().preflight(definition,pairs)
    c.ComponentRegistry=Lab
