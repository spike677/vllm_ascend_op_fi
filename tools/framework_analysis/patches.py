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
                row.update(target=target, replacements=replacements, module=module)
                # Imported aliases and module-local assignment aliases such as
                # _GDN_PATCH_TARGET may denote the same original class.
                for key in {target, source.resolve(module + '.' + target).get('symbol', target),
                            source.resolve(target).get('symbol', target)}:
                    self.by_target.setdefault(key, []).append(row)

    def _direct(self, symbol):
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

    def candidates(self, symbol):
        """Return every edge with its ordered provenance. Never infer installation."""
        rows = []
        def visit(current, chain, prior, guards, steps):
            for item in self._direct(current):
                if len(rows) >= 1024:
                    raise ValueError('PATCH_GRAPH_LIMIT')
                next_symbol = item['resolution'].get('symbol', item['symbol'])
                reason = ('PATCH_CYCLE' if next_symbol in prior else
                          'PATCH_DEPTH_LIMIT' if len(chain) >= 32 else None)
                path = chain + (next_symbol,)
                conditions = guards + item['conditions']
                origins = steps + [dict(module=item['patch']['module'],
                                        line=item['patch']['line'], activation=item['activation'])]
                rows.append(dict(item, chain=path, steps=origins, conditions=conditions,
                                 gap=reason, activation_proven=False))
                if not reason:
                    visit(next_symbol, path, prior | {next_symbol}, conditions, origins)
        start = symbol.replace(':', '.')
        visit(start, (start,), {start}, [], [])
        return rows

    def review_chain(self, target, expected, contract):
        """Review a unique complete replacement chain, not merely the last method name."""
        rows = self.candidates(target)
        chain = (target.replace(':', '.'), *expected)
        if (not expected or len(rows) != len(expected)
                or any(row['gap'] or row['chain'] != chain[:i+2]
                       or row['resolution']['status'] != 'RESOLVED_SOURCE'
                       for i, row in enumerate(rows)) or
                any(item['target'] in chain for item in self.unresolved)):
            raise ValueError('PATCH_CHAIN_UNVERIFIED:' + target)
        from p3_static_registry import patch_declarations
        for row in rows:
            patch = row['patch']
            module = patch['module']
            data = self.source.load(module)
            # Reconcile the indexed declaration to the actual AST, including
            # the aliased owner. A stale inventory is never a binding proof.
            statements = patch_declarations(ast.unparse(data['tree']), module)
            def matches(declaration):
                target = declaration['target']
                if declaration['kind'] == 'setattr':
                    target += '.' + str(ast.literal_eval(declaration['attribute']))
                return (target == patch['target'] and declaration['kind'] == patch['kind']
                        and declaration['replacement'] == patch['replacement']
                        and declaration['conditions'] == patch['conditions']
                        and declaration['activation'] == patch['activation'])
            if sum(matches(decl) for decl in statements) != 1:
                raise ValueError('PATCH_DECLARATION_DRIFT:' + module)
        contract.review(self.source.node(rows[-1]['resolution']))
        return rows[-1]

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
