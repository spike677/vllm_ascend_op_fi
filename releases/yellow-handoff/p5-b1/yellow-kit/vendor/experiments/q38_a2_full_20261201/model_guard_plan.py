"""Read-only AST candidates, activated only inside actual model steps.

An if-line hit proves evaluation, not the branch outcome. A raise-line hit
proves entry to that failure branch. Neither grants recovery qualification.
"""
import ast
import hashlib


def checks_for_source(path, raw):
    tree = ast.parse(raw)
    sha = hashlib.sha256(raw).hexdigest()
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    rows = {}

    def register(node, guard, kind):
        current = guard
        names = []
        while current in parents:
            current = parents[current]
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(current.name)
        key = node.lineno
        row = rows.setdefault(key, dict(path=path, sha256=sha, scope='model_step',
            check_line=key, callable='.'.join(reversed(names)), checks=[]))
        row['checks'].append(dict(kind=kind, failure_line=guard.lineno,
            expression=ast.unparse(guard), classification='AWAIT_ACTUAL_MODEL_STEP_AND_BOUNDARY_REVIEW'))

    for node in ast.walk(tree):
        if isinstance(node, ast.Raise):
            register(node, node, 'failure_branch')
            current = node
            # The nearest conditional in this function is the check location.
            # Do not incorrectly borrow an enclosing caller/class condition.
            while current in parents:
                current = parents[current]
                if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    break
                if isinstance(current, ast.If):
                    register(current, node, 'condition_evaluated_outcome_unknown')
                    break
        elif isinstance(node, ast.Assert):
            register(node, node, 'assert_evaluated_outcome_unknown')
        elif isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ''
            if name in ('require', '_require', 'reject_unknown'):
                register(node, node, 'contract_call_evaluated_outcome_unknown')
    return [rows[k] for k in sorted(rows)]


def installed_checks(root, repository_members, source_manifest):
    """Translate reviewed repository paths to installed package paths only."""
    root = root.resolve()
    result = []
    seen = set()
    for member in sorted(repository_members):
        if not member.endswith('.py'):
            continue
        if member.startswith('src/demoncat/'):
            installed = member.removeprefix('src/')
        elif member.startswith('fault39/src/demoncat_fault39/'):
            installed = member.removeprefix('fault39/src/')
        elif member.startswith(('fault_injection/', 'engineering_closure/')):
            installed = member
        else:
            raise ValueError('GUARD_PLAN_NON_PRODUCT_MEMBER:' + member)
        path = (root / installed).resolve()
        if not path.is_relative_to(root) or installed in seen:
            raise ValueError('GUARD_PLAN_PATH_OR_DUPLICATE')
        seen.add(installed)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != source_manifest[member]['sha256']:
            raise ValueError('GUARD_PLAN_INSTALLED_SOURCE_MISMATCH:' + member)
        result.extend(checks_for_source(installed, raw))
    return result
