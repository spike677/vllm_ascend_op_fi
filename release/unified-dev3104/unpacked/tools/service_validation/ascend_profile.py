"""Read-only static Ascend dispatch preflight. No framework initialization or device query."""
import argparse
import ast
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path


def discover(read):
    """Read the hardware table, adapter factory and actual method definitions together."""
    inputs={}
    def tree(key):
        path='device/'+key+'.py'
        buf=read(path)
        inputs[path]=sha256(buf).hexdigest()
        return ast.parse(buf,filename=path)
    hardware,profiles,ops=map(tree,('hardware','hardware_profile','device_op'))
    kinds={line.targets[0].id:ast.literal_eval(line.value)
           for item in hardware.body if isinstance(item,ast.ClassDef) and item.name=='AscendDeviceType'
           for line in item.body if isinstance(line,ast.Assign) and isinstance(line.targets[0],ast.Name)}
    methods={c.name:{f.name:dict(line=f.lineno,args=ast.unparse(f.args)) for f in c.body
                     if isinstance(f,ast.FunctionDef)}
             for c in ops.body if isinstance(c,ast.ClassDef)}
    factory={}
    for fn in ops.body:
        if isinstance(fn,ast.FunctionDef) and fn.name=='get_device_adaptor':
            for node in ast.walk(fn):
                if isinstance(node,ast.Dict):
                    for k,v in zip(node.keys,node.values):
                        if isinstance(k,ast.Attribute) and isinstance(v,ast.Name):
                            factory[ast.unparse(k)]=v.id
    table={}
    for node in ast.walk(profiles):
        if not isinstance(node,ast.Call) or ast.unparse(node.func)!='HardwareProfile':
            continue
        values={f.arg:ast.unparse(f.value) for f in node.keywords}
        family=values.get('_device_type','').split('.')[-1]
        if family not in kinds:
            continue
        adapter=factory.get(values['device_adaptor_family'])
        if not adapter or adapter not in methods or family in table:
            raise ValueError('ADAPTOR_DISPATCH:'+family)
        table[family]=dict(line=node.lineno,values=values,adapter=adapter,
                           enum=kinds[family],overrides=methods[adapter])
    if not {'A2','A3','A5'}<=table.keys():
        raise ValueError('INCOMPLETE_HARDWARE_PROFILES')
    return dict(source_sha256=inputs,profiles=table,devices_used=False,qualification_granted=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,help='Directory containing the vllm_ascend package sources')
    args=parser.parse_args()
    root=args.source
    if root is None:
        root=Path(find_spec('vllm_ascend').origin).parent
    print(json.dumps(discover(lambda name:(root/name).read_bytes()),sort_keys=True))


if __name__=='__main__':
    main()
