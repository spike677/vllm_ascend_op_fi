"""Source facts for the actual Ascend V2 ModelState factory and logits bridge."""
import ast
import hashlib
from framework_analysis.profile_review import evidence


def references(tree,kind):
    assert kind in ('ordinary','qwen38','qwen4')
    symbols=['vllm_ascend.worker.v2.model_states._resolve_ascend_model_state_cls',
             'vllm_ascend.worker.v2.model_states.init_asecnd_model_state',
             'vllm.v1.worker.gpu.model_states.interface.ModelState.compute_sample_logits']
    classes=['vllm.v1.worker.gpu.model_states.default.DefaultModelState']
    if kind in ('ordinary','qwen38'):classes+=['vllm_ascend.worker.v2.model_states.default.AscendModelState']
    if kind in ('qwen38','qwen4'):classes+=['vllm.v1.worker.gpu.model_states.mamba_hybrid.MambaHybridModelState']
    if kind=='qwen38':classes+=['vllm_ascend.worker.v2.model_states.mamba_hybrid.AscendMambaHybridModelState']
    if kind=='qwen4':
        classes+=['vllm.models.qwen4_exp.amd.model_state.Qwen4ExpModelState']
        symbols+=['vllm.models.qwen4_exp.amd.model.Qwen4ExpForConditionalGeneration.get_model_state_cls']
    for name in classes:
        node=tree.node(tree.resolve(name))
        assert not any(isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='compute_sample_logits' for n in node.body),'STATE_OVERRIDES_LOGITS:'+name
    bridge=tree.node(tree.resolve(symbols[2]))
    assert any(isinstance(n,ast.Call) and ast.unparse(n.func)=='cast(Any, self.model).compute_logits' for n in ast.walk(bridge))
    refs=[evidence(tree,s) for s in symbols+classes]
    path='vllm_ascend/patch/worker/patch_model_state.py';raw=(tree.root/path).read_bytes();lines=raw.decode().splitlines()
    hits=[i+1 for i,line in enumerate(lines) if line.strip()=='model_runner.init_model_state = init_asecnd_model_state']
    assert len(hits)==1,'ASCEND_FACTORY_PATCH_REQUIRED'
    refs.append(dict(path=path,sha256=hashlib.sha256(raw).hexdigest(),line=hits[0],symbol='Ascend V2 model-state factory replacement'))
    return refs
