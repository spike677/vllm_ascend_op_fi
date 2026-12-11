"""Candidate replacements from the SHA-checked M1 inventory, never activation."""
import ast
from .framework_profile import oot_protocol, ancestry


class PatchIndex:
    def __init__(self, source, packets=()):
        self.source = source
        self.by_target = {}
        self.unresolved = []
        self.custom_ops = []
        self.protocol = oot_protocol(source)
        for packet in packets:
            module = packet['path'].removesuffix('.py').replace('/', '.')
            if module.endswith('.__init__'):
                module = module[:-9]
            data = source.load(module)
            if data is None or data['sha256'] != packet['sha256']:
                raise ValueError('PATCH_SOURCE_CHANGED')
            for declaration in packet['declarations']:
                row = dict(declaration, path=data['path'], sha256=data['sha256'],
                           activation_proven=False)
                if row['kind'].startswith('custom_op_'):
                    row['replacements'] = source.expand(module, row['replacement'])
                    self.custom_ops.append(row)
                    continue
                target = row['target']
                if row['kind'] == 'setattr':
                    try:
                        attr = ast.literal_eval(row['attribute'])
                    except (ValueError, SyntaxError):
                        attr = None
                    if not isinstance(attr, str) or not attr.isidentifier():
                        self.unresolved.append(dict(row, reason='DYNAMIC_PATCH_ATTRIBUTE'))
                        continue
                    target += '.' + attr
                if not all(part.isidentifier() for part in target.split('.')):
                    self.unresolved.append(dict(row, reason='DYNAMIC_PATCH_TARGET'))
                    continue
                replacements = source.expand(module, row['replacement'])
                row.update(target=target, replacements=replacements)
                self.by_target.setdefault(target, []).append(row)

    def candidates(self, symbol):
        symbol = symbol.replace(':', '.')
        resolved = self.source.resolve(symbol)
        keys = {symbol, resolved.get('symbol', symbol)}
        rows = []
        seen = set()
        for key in sorted(keys):
            for patch in self.by_target.get(key, []):
                identity = (patch['path'], patch['line'], patch['target'])
                if identity in seen:
                    continue
                seen.add(identity)
                for replacement in patch['replacements']:
                    rows.append(dict(symbol=replacement['symbol'],
                        conditions=patch['conditions'] + replacement['conditions'],
                        activation=patch['activation'], resolution=self.source.resolve(replacement['symbol']),
                        patch=patch, selection='PATCH_ACTIVATION_AND_ORDER_REQUIRED'))
        return rows

    def custom_candidates(self, resolved):
        if resolved.get('kind') != 'ClassDef' or not self.protocol['base_classes']:
            return []
        if not set(self.protocol['base_classes']).intersection(ancestry(self.source, resolved['symbol'])):
            return []
        name = self.source.node(resolved).name
        rows = []
        for patch in self.custom_ops:
            if patch['target'] != name:
                continue
            for replacement in patch['replacements']:
                rows.append(dict(symbol=replacement['symbol'], conditions=patch['conditions'] + replacement['conditions'],
                    activation=patch['activation'], resolution=self.source.resolve(replacement['symbol']),
                    patch=patch, framework_protocol=self.protocol,
                    selection='OOT_REGISTRATION_AND_CONSTRUCTOR_ACTIVATION_REQUIRED'))
        return rows
