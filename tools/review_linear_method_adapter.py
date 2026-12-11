"""Pin the new-image quantization dispatch wrapper after checking its contract."""
import ast
import hashlib


def review(path):
    raw=path.read_bytes();tree=ast.parse(raw)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='AscendLinearMethod')
    methods={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    init=methods['__init__'];assert ast.unparse(init.body[0])=='self.quant_method = scheme' and len(init.body)==1
    node=methods['apply']
    assert [x.arg for x in node.args.args]==['self','layer','x','bias']
    assert len(node.body)==2 and isinstance(node.body[0],ast.If) and isinstance(node.body[1],ast.Return)
    assert ast.unparse(node.body[1].value)=='self.quant_method.apply(layer, x, bias, tp_rank)'
    branch=node.body[0];assert ast.unparse(branch.test)=='isinstance(layer, RowParallelLinear)'
    assert len(branch.body)==1 and isinstance(branch.body[0],ast.If)
    row=branch.body[0]
    expected="if layer.prefix.find('o_proj') != -1 and oproj_tp_enable():\n    tp_rank = get_otp_group().rank_in_group\nelif layer.prefix.find('down_proj') != -1 and mlp_tp_enable():\n    tp_rank = get_mlp_tp_group().rank_in_group\nelse:\n    tp_rank = get_tensor_model_parallel_rank()"
    assert ast.dump(row,include_attributes=False)==ast.dump(ast.parse(expected).body[0],include_attributes=False)
    assert len(branch.orelse)==1 and ast.unparse(branch.orelse[0])=='tp_rank = 0'
    return dict(path='vllm_ascend/quantization/method_adapters.py',sha256=hashlib.sha256(raw).hexdigest(),line=node.lineno,end_line=node.end_lineno,
        callable='AscendLinearMethod.apply',reason='Forwards the identical layer/x/bias once to the selected scheme; only selects tp_rank. This source pin grants no scheme, MoE, KV, operand or subgroup eligibility.')
