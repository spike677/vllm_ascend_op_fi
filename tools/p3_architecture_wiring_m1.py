"""S3: installed constructor/forward edges plus exact deployment inputs, no imports."""
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
from p3_static_registry import walk_statements, source_ref
from prepare_p3_static_sources import SOURCE
from generate_p3_framework_read_rules import DOC,IMAGES
from p3_component_specs import reference

ROOT=Path(__file__).resolve().parents[1]
FILES={
 'qwen38':['vllm/model_executor/models/qwen3_5.py','vllm/model_executor/models/qwen3_next.py',
           'vllm_ascend/patch/worker/patch_qwen3_5.py','vllm_ascend/models/qwen3_5_vl.py'],
 'qwen4':['vllm/models/qwen4_exp/amd/model.py','vllm/models/qwen4_exp/amd/hyperconnection.py',
          'vllm_ascend/models/qwen4_exp/__init__.py','vllm_ascend/models/qwen4_exp/model.py',
          'vllm_ascend/models/qwen4_exp/qsa.py']}


def declarations(text):
    tree=ast.parse(text);classes=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.ClassDef):continue
        methods=[]
        for method in node.body:
            if not isinstance(method,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
            if method.name not in ('__init__','forward','forward_oot','compute_logits','_forward_core','_forward_core_rocm'):continue
            writes=[];calls=[];config=set()
            for stmt,conditions,scope in walk_statements(method.body):
                targets=stmt.targets if isinstance(stmt,ast.Assign) else [stmt.target] if isinstance(stmt,ast.AnnAssign) else []
                for target in targets:
                    name=ast.unparse(target)
                    if name.startswith('self.') and getattr(stmt,'value',None) is not None:
                        writes.append(dict(target=name,expression=ast.unparse(stmt.value),line=stmt.lineno,conditions=list(conditions)))
                # A call's own line is retained once; branches retain their guards.
                values=[stmt.value] if isinstance(stmt,(ast.Expr,ast.Assign,ast.AnnAssign,ast.Return)) and getattr(stmt,'value',None) is not None else []
                for value in values:
                    for call in ast.walk(value):
                        if isinstance(call,ast.Call):
                            calls.append(dict(callee=ast.unparse(call.func),line=call.lineno,conditions=list(conditions)))
            for attr in ast.walk(method):
                if isinstance(attr,ast.Attribute):
                    expr=ast.unparse(attr)
                    if expr.startswith(('config.','vllm_config.','parallel_config.','cache_config.','self.config.')):config.add(expr)
            methods.append(dict(name=method.name,line=method.lineno,end_line=method.end_lineno,
                writes=writes,calls=calls,config_fields=sorted(config)))
        classes.append(dict(name=node.name,line=node.lineno,bases=[ast.unparse(b) for b in node.bases],methods=methods))
    return classes


def deployment(name):
    root=ROOT/'.codex-tmp/p3-deployment-inputs-20261210'/name
    cfg=json.loads((root/'config.json').read_bytes());text=cfg.get('text_config',cfg)
    quant=json.loads((root/'quant_model_description.json').read_bytes())
    weights={k:v for k,v in quant.items() if k.endswith('.weight') and isinstance(v,str)}
    grouped={}
    for path,kind in weights.items():
        if '.layers.' in path:
            owner, tail=path.split('.layers.',1)
            suffix=tail.split('.',1)[1]
            # Checkpoint MTP/vision layers must not inflate main decoder counts.
            grouped.setdefault(owner,{}).setdefault(suffix,Counter())[kind]+=1
    return dict(config_sha256=hashlib.sha256((root/'config.json').read_bytes()).hexdigest(),
        quantization_sha256=hashlib.sha256((root/'quant_model_description.json').read_bytes()).hexdigest(),
        architectures=cfg.get('architectures'),text_model_type=text.get('model_type'),
        layers=text.get('num_hidden_layers'),layer_types=dict(Counter(text.get('layer_types',[]))),
        selected_config={k:text.get(k) for k in ('hidden_size','intermediate_size','num_attention_heads','num_key_value_heads',
            'num_experts','num_experts_per_tok','moe_intermediate_size','head_dim','linear_num_key_heads','linear_num_value_heads',
            'linear_key_head_dim','linear_value_head_dim','indexer_budget','indexer_n_heads','indexer_compress_ratio','compress_ratio','ple_layer_num','hc_count','hc_lowrank')},
        weight_formats_scope='entire checkpoint, including auxiliary/MTP and vision weights',
        weight_formats=dict(Counter(weights.values())),
        layer_weight_formats_by_owner={owner:{k:dict(v) for k,v in sorted(group.items())}
            for owner,group in sorted(grouped.items())})


def selected_wiring(architecture,text,*,pcp=1,mtp=False):
    """Evaluate reviewed constructor conditions, never infer runtime qualification."""
    kinds=text['layer_types'];assert len(kinds)==text['num_hidden_layers'],'LAYER_CONFIG_LENGTH'
    gdn=[i for i,k in enumerate(kinds) if k=='linear_attention']
    attention=[i for i,k in enumerate(kinds) if k=='full_attention']
    assert len(gdn)+len(attention)==len(kinds),'UNREVIEWED_LAYER_TYPE'
    if architecture=='qwen38':
        assert text['model_type'] in ('qwen3_5_text','qwen3_5_moe_text'),'UNREVIEWED_QWEN38_MODEL_TYPE'
        dense=text['model_type']=='qwen3_5_text'
        return dict(gdn_layers=gdn,attention_layers=attention,attention='Qwen3NextAttention',
            mlp='Qwen3NextMLP' if dense else 'Qwen3NextSparseMoeBlock',
            norms=['input_layernorm','post_attention_layernorm'],
            state_owners=['paged K/V','GDN conv','GDN SSM']+(['speculative/checkpoint states'] if mtp else []))
    assert architecture=='qwen4','UNREVIEWED_ARCHITECTURE'
    qsa=text.get('indexer_n_heads') is not None
    return dict(gdn_layers=gdn,attention_layers=attention,
        attention='AscendQwen4ExpQSAAttention' if qsa else 'Qwen3NextAttention',
        mlp='Qwen4ExpSparseMoeBlock',norms=['attn_hyper_connection','mlp_hyper_connection','final_mixer'],
        ple='AscendPCPPLELayer' if pcp>1 else 'Qwen4ExpPLELayer',
        state_owners=['paged K/V','GDN conv','GDN SSM']+(['raw/compressor ring','compressed key','selection/shared topk'] if qsa else [])
            +(['speculative/checkpoint states','MTP reused selection'] if mtp else []))


def effective(architecture,image):
    root=ROOT/'.codex-tmp/p3-deployment-inputs-20261210'/('original' if architecture=='qwen38' else 'new_model')
    cfg=json.loads((root/'config.json').read_bytes());text=cfg.get('text_config',cfg)
    if architecture=='qwen4' and image=='026':
        return dict(status='ENVIRONMENT_UNREGISTERED',selected=None,qualification_granted=False)
    if architecture=='qwen38':
        refs=[reference(image,'vllm/model_executor/models/qwen3_5.py',
            'self.layer_type == "linear_attention"','config.model_type == "qwen3_5_text"'),
            reference(image,'vllm_ascend/patch/worker/__init__.py','import vllm_ascend.patch.worker.patch_qwen3_5'),
            reference(image,'vllm_ascend/patch/worker/patch_qwen3_5.py','Qwen3NextAttention.forward =','_GDN_PATCH_TARGET._forward_core =')]
    else:
        refs=[reference(image,'vllm/models/qwen4_exp/amd/model.py','if layer_type == "linear_attention":',
            'use_qsa =','self.mlp = Qwen4ExpSparseMoeBlock','self.attn_hyper_connection = GatedResidual('),
            reference(image,'vllm_ascend/models/qwen4_exp/model.py','upstream_model.Qwen4ExpQSAAttention =',
                'upstream_model.GatedResidual =','upstream_model.Qwen4ExpPLELayer =')]
    return dict(status='REVIEWED_CONFIG_BRANCHES',selected=selected_wiring(architecture,text),source_evidence=refs,
        launch_conditions=dict(hardware='A2/910B',tensor_parallel_size=2,pcp=1,dcp=1,pp=1,
            eager=True,prefix_caching=False,speculative_config=None),
        patch_activation='026: not is_310p; new image: STANDARD_WORKER_PATCHES. Worker imports before model construction.',
        runtime_bindings=['Confirm selected callable module/file SHA and cached aliases on all workers before arm',
            'Resolve actual quant_method after weights postprocessing; preserve PreparedLinearInput branch',
            'Resolve actual static_forward_context cache views after allocation and actual process groups'],
        unresolved_runtime_conditions=['Actual fused-QKV/rotary eligibility','actual quantization postprocessing/chunk and shared packet eligibility',
            'PCP/SP/EP, MTP and prefix if enabled require their own scope, not these disabled/default assumptions'],
        qualification_granted=False)


def main():
    outputs=[]
    for image in IMAGES:
        for architecture in FILES:
            root=SOURCE/image;found=[];absent=[]
            for rel in FILES[architecture]:
                path=root/rel
                if not path.exists():absent.append(rel);continue
                found.append(dict(**source_ref(path,root),classes=declarations(path.read_text(encoding='utf8'))))
            outputs.append(dict(image=image,image_digest=IMAGES[image],architecture=architecture,
                sources=found,missing_source_paths=absent,
                status='REVIEWED_CONSTRUCTOR_CONDITIONS_RUNTIME_BINDING_REQUIRED',effective_wiring=effective(architecture,image),
                deployment=deployment('original' if architecture=='qwen38' else 'new_model')))
    result=dict(schema='p3.architecture-wiring-declarations.v1',entries=outputs,
        source_only=True,models_instantiated=False,qualifications_granted=False,
        scope='Constructor/forward declarations, not all effective branches. Resolve inheritance, import patches and config before binding.')
    path=DOC/'p3-architecture-wiring-20261210.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    for row in outputs:print(row['image'],row['architecture'],'sources',len(row['sources']),'missing',row['missing_source_paths'])

if __name__=='__main__':main()
