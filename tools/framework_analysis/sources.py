"""Lazy, SHA-checked AST access and explicit Python symbol resolution."""
import ast
import hashlib
from pathlib import Path
from p3_static_registry import walk_statements


class SourceTree:
    def __init__(self, root, manifest):
        self.root = Path(root).resolve()
        self.manifest = manifest
        self.cache = {}
        self.used = {}

    def module_path(self, module):
        if not module or not all(p.isidentifier() for p in module.split('.')):
            return None
        for suffix in ('.py', '/__init__.py'):
            rel = module.replace('.', '/') + suffix
            if rel in self.manifest:
                return rel
        return None

    def load(self, module):
        rel = self.module_path(module)
        if rel is None:
            return None
        if rel in self.cache:
            return self.cache[rel]
        path = (self.root / rel).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('SOURCE_PATH_ESCAPE')
        raw = path.read_bytes()
        expected = self.manifest[rel]
        expected = expected['sha256'] if isinstance(expected, dict) else expected
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected:
            raise ValueError('SOURCE_SHA_CHANGED:' + rel)
        tree = ast.parse(raw, filename=rel)
        package = module if rel.endswith('/__init__.py') else module.rpartition('.')[0]
        aliases = {}; declarations = {}
        for node, guards, scope in walk_statements(tree.body):
            if scope:
                continue
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                declarations.setdefault(node.name, []).append((node, guards))
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    parts = package.split('.') if package else []
                    if node.level > len(parts) + 1:
                        continue
                    base = '.'.join(parts[:len(parts) - node.level + 1])
                    base = '.'.join(p for p in (base, node.module) if p)
                else:
                    base = node.module or ''
                for alias in node.names:
                    if alias.name != '*':
                        aliases.setdefault(alias.asname or alias.name, []).append(
                            ('.'.join(p for p in (base, alias.name) if p), guards, node.lineno))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split('.')[0]
                    aliases.setdefault(local, []).append((alias.name if alias.asname else local, guards, node.lineno))
            elif isinstance(node, ast.Assign) and isinstance(node.value, (ast.Name, ast.Attribute)):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        aliases.setdefault(target.id, []).append((ast.unparse(node.value), guards, node.lineno))
        result = dict(module=module, path=rel, sha256=digest, tree=tree,
                      declarations=declarations, aliases=aliases)
        self.cache[rel] = result; self.used[rel] = digest
        return result

    def expand(self, module, expression):
        data = self.load(module)
        if data is None:
            return [dict(symbol=expression, conditions=[], status='SOURCE_MISSING')]
        first, dot, rest = expression.partition('.')
        if first in data['declarations']:
            return [dict(symbol=module + '.' + expression, conditions=[], status='CANDIDATE')]
        options = data['aliases'].get(first, [])
        if options:
            return [dict(symbol=target + (dot + rest if dot else ''), conditions=list(guards),
                         line=line, status='CANDIDATE') for target, guards, line in options]
        return [dict(symbol=expression, conditions=[], status='UNRESOLVED_EXPRESSION')]

    def resolve(self, symbol, seen=()):
        symbol = symbol.replace(':', '.')
        if symbol in seen or len(seen) >= 32:
            return dict(symbol=symbol, status='ALIAS_CYCLE_OR_DEPTH_LIMIT')
        parts = symbol.split('.')
        for n in range(len(parts) - 1, 0, -1):
            module = '.'.join(parts[:n]); data = self.load(module)
            if data is None:
                continue
            tail = parts[n:]; name = tail[0]
            declarations = data['declarations'].get(name, [])
            if len(declarations) == 1 and not declarations[0][1]:
                node = declarations[0][0]
                for child in tail[1:]:
                    node = next((x for x in getattr(node, 'body', [])
                                 if isinstance(x, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                                 and x.name == child), None)
                    if node is None:
                        return dict(symbol=symbol, status='MEMBER_OR_INHERITED_LOOKUP_REQUIRED')
                return dict(symbol=symbol, module=module, local_name='.'.join(tail),
                            kind=type(node).__name__, status='RESOLVED_SOURCE',
                            path=data['path'], sha256=data['sha256'], line=node.lineno,
                            end_line=node.end_lineno)
            if declarations:
                return dict(symbol=symbol, status='CONDITIONAL_DECLARATION',
                            conditions=[list(g) for _, g in declarations])
            aliases = data['aliases'].get(name, [])
            if len(aliases) == 1 and not aliases[0][1]:
                target = aliases[0][0]
                # A local assignment alias may need one additional import expansion.
                if not target.startswith(('vllm.', 'vllm_ascend.', 'torch.', 'transformers.')):
                    first = target.partition('.')[0]
                    if first in data['declarations'] or first in data['aliases']:
                        target = module + '.' + target
                return self.resolve(target + ('.' + '.'.join(tail[1:]) if len(tail) > 1 else ''), seen + (symbol,))
            if aliases:
                return dict(symbol=symbol, status='CONDITIONAL_OR_AMBIGUOUS_ALIAS',
                            candidates=[dict(symbol=t, conditions=list(g), line=l) for t,g,l in aliases])
            from .lazy_exports import target
            exported=target(data['tree'],module,name)
            if exported:
                result=self.resolve(exported + ('.'+'.'.join(tail[1:]) if len(tail)>1 else ''),seen+(symbol,))
                result=dict(result)
                result['lazy_exports']=[dict(path=data['path'],sha256=data['sha256'],symbol=symbol,target=exported),
                                        *result.get('lazy_exports',[])]
                return result
            return dict(symbol=symbol, status='DYNAMIC_OR_MISSING_SYMBOL', path=data['path'], sha256=data['sha256'])
        return dict(symbol=symbol, status='SOURCE_NOT_IN_SNAPSHOT')

    def node(self, resolved):
        data = self.load(resolved['module'])
        return next(n for n in ast.walk(data['tree']) if getattr(n, 'lineno', None) == resolved['line']
                    and type(n).__name__ == resolved['kind'])

    def inheritance(self, symbol, seen=()):
        resolved = self.resolve(symbol)
        if resolved['status'] != 'RESOLVED_SOURCE' or resolved.get('kind') != 'ClassDef':
            return dict(resolution=resolved, bases=[], status='PARTIAL', mro=None)
        canonical = resolved['symbol']
        if canonical in seen:
            return dict(resolution=resolved, bases=[], status='INHERITANCE_CYCLE', mro=None)
        bases = []
        if not self.node(resolved).bases:
            bases.append(dict(status='RESOLVED', mro=['builtins.object']))
        for base in self.node(resolved).bases:
            choices = self.expand(resolved['module'], ast.unparse(base))
            if len(choices) != 1 or choices[0]['conditions']:
                bases.append(dict(status='DYNAMIC_BASE', candidates=choices, mro=None))
            elif choices[0]['symbol'] == 'object':
                bases.append(dict(status='RESOLVED', mro=['builtins.object']))
            else:
                bases.append(self.inheritance(choices[0]['symbol'], seen + (canonical,)))
        if any(b.get('mro') is None for b in bases):
            return dict(resolution=resolved, bases=bases, status='PARTIAL', mro=None)
        sequences = [list(b['mro']) for b in bases] + [[b['mro'][0] for b in bases]]
        mro = [canonical]
        while any(sequences):
            sequences = [s for s in sequences if s]
            head = next((s[0] for s in sequences if all(s[0] not in other[1:] for other in sequences)), None)
            if head is None:
                return dict(resolution=resolved, bases=bases, status='INCONSISTENT_MRO', mro=None)
            mro.append(head)
            for seq in sequences:
                if seq and seq[0] == head:seq.pop(0)
        return dict(resolution=resolved, bases=bases, status='RESOLVED', mro=mro)
