"""Framework protocol adapters, independent of model names or version strings."""
import ast
import hashlib


# Reviewed in both archived stacks. Keys are class names because the framework's
# __new__ explicitly indexes op_registry_oot by cls.__name__, not decorator name.
# An interface change requires review; the package version cannot bypass it.
OOT_PROTOCOL = {
    'PluggableLayer': {
        '__new__': '654370aeec7fe91792404b00251deb9c24acd4a7de452a535ed6b8b63759dcfa',
        'register_oot': '10917f5fa01b368821d440052b7eee9b666d721374dc0258f82bb05762435692',
    },
    'CustomOp': {
        '__new__': 'c6b33d39826e8d3adf9ad4e3153fc2e47e0452cb8ed4eb96c900fbd4d0cbbd1e',
        'register_oot': '405fb0b42e9b4dfb5dc6acb44545894bfd07562f7f83941c18ef0d0825717d92',
    },
}


def oot_protocol(source):
    module = 'vllm.model_executor.custom_op'
    data = source.load(module)
    if data is None:
        return dict(status='FRAMEWORK_SOURCE_MISSING', base_classes=[])
    classes = []
    checks = []
    for name, expected in OOT_PROTOCOL.items():
        node = next((n for n in data['tree'].body if isinstance(n, ast.ClassDef) and n.name == name), None)
        actual = {} if node is None else {
            n.name: hashlib.sha256(ast.dump(n, include_attributes=False).encode()).hexdigest()
            for n in node.body if isinstance(n, ast.FunctionDef) and n.name in expected}
        okay = actual == expected
        checks.append(dict(class_name=name, methods=actual, compatible=okay))
        if okay:
            classes.append(module + '.' + name)
    return dict(status='REVIEWED_CLASS_NAME_OOT_PROTOCOL' if classes else 'INTERFACE_REVIEW_REQUIRED',
                base_classes=classes, checks=checks, path=data['path'], sha256=data['sha256'],
                activation_proven=False)


def ancestry(source, symbol, seen=()):
    resolved = source.resolve(symbol)
    if resolved['status'] != 'RESOLVED_SOURCE' or resolved.get('kind') != 'ClassDef':
        return set()
    canonical = resolved['symbol']
    if canonical in seen or len(seen) >= 32:
        return set()
    found = {canonical}
    for base in source.node(resolved).bases:
        for choice in source.expand(resolved['module'], ast.unparse(base)):
            if not choice['conditions']:
                found.update(ancestry(source, choice['symbol'], seen + (canonical,)))
    return found
