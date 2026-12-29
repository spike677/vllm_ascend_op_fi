"""C37 admission for the runner's declared function and dependency closure."""
import inspect
from pathlib import Path
import types
from .source_contracts import check_source_contract
from .stack import binding_observation


def live_identity(runner):
    """Identity of declared entry code, wrapper links and captured callables."""
    result = []
    for cls in type(runner).__mro__:
        for name in ('execute_model', 'sample_tokens', 'prepare_inputs', 'sample', '_model_forward'):
            fn = vars(cls).get(name)
            seen = set()
            while inspect.isfunction(fn) and id(fn) not in seen:
                seen.add(id(fn))
                nxt = inspect.getattr_static(fn, '__wrapped__', None)
                cells = []
                for cell in fn.__closure__ or ():
                    value = cell.cell_contents
                    context = getattr(value, '__self__', None)
                    cells.append((id(value), getattr(context, 'mode', None)))
                result.append((cls, name, id(fn), id(fn.__code__), id(nxt), tuple(cells)))
                fn = nxt
    return tuple(result)


def code_identity(code):
    """Executable identity excluding filenames/line numbers, including closure slots."""
    return (code.co_code, code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
            code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount, code.co_flags,
            tuple(code_identity(x) if isinstance(x, types.CodeType) else x for x in code.co_consts))


def source_code_matches(fn, path):
    root = compile(Path(path).read_bytes(), str(path), 'exec', dont_inherit=True)
    def codes(code):
        yield code
        for item in code.co_consts:
            if isinstance(item, types.CodeType):yield from codes(item)
    matches = [c for c in codes(root) if c.co_qualname == fn.__code__.co_qualname]
    return len(matches) == 1 and code_identity(matches[0]) == code_identity(fn.__code__)


def verified_chain(fn, contracts):
    """Check every wrapper, its executable code and the actual next closure target."""
    from .reviewed_runner_contracts import CONTRACTS
    import torch
    inference_wrapper = torch.inference_mode()(lambda: None)
    seen = set(); observations = []
    while inspect.isfunction(fn) and id(fn) not in seen:
        seen.add(id(fn)); nxt = inspect.getattr_static(fn, '__wrapped__', None)
        path = inspect.getsourcefile(fn)
        if nxt is None:
            check = check_source_contract(path, contracts)
            if not check['admissible'] or fn.__qualname__ not in check['entry_observations'] or not source_code_matches(fn, path):
                raise ValueError('B3_RUNNER_SOURCE_CONTRACT_UNPROVEN')
            observations.append(check)
            return observations
        closure = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__ or ())))
        if not any(value is nxt for value in closure.values()):
            raise ValueError('B3_RUNNER_WRAPPED_CLOSURE_MISMATCH')
        if code_identity(fn.__code__) == code_identity(inference_wrapper.__code__):
            factory = closure.get('ctx_factory')
            context = getattr(factory, '__self__', None)
            if type(context) is not torch.inference_mode or context.mode is not True:
                raise ValueError('B3_RUNNER_INFERENCE_CONTEXT_UNPROVEN')
            observations.append(dict(contract='installed_torch.inference_mode', source_path=path))
        else:
            options = CONTRACTS['runtime_guard_wrappers'] + CONTRACTS['eplb_wrapper']
            check = check_source_contract(path, options)
            if not check['admissible'] or not source_code_matches(fn, path):
                raise ValueError('B3_RUNNER_WRAPPER_SOURCE_UNPROVEN')
            if any(not (value is nxt or type(value) is bool and value is False) for value in closure.values()):
                raise ValueError('B3_RUNNER_WRAPPER_CLOSURE_UNPROVEN')
            observations.append(check)
        fn = nxt
    raise ValueError('B3_RUNNER_WRAPPER_CYCLE_OR_NONFUNCTION')


def verify_runner(runner, protocol):
    from .reviewed_runner_contracts import CONTRACTS
    names = ('execute_model', 'sample_tokens')
    if protocol == 'prepared_batch':
        names += ('prepare_inputs', 'sample')
    rows = []
    for name in names:
        binding = binding_observation(runner, name)
        if not binding['admissible']:
            raise ValueError('B3_RUNNER_FUNCTION_BINDING_UNPROVEN:' + name)
        declared = inspect.getattr_static(type(runner), name)
        chain = verified_chain(declared, CONTRACTS[protocol])
        rows.append(dict(method=name, binding=binding, source=chain))
    if protocol == 'prepared_batch':
        # super().sample_tokens clears the state before the logits call. Its
        # implementation is part of the contract, not just the leaf class.
        matches = []
        for cls in type(runner).__mro__[1:]:
            fn = vars(cls).get('sample_tokens')
            if inspect.isfunction(fn):
                chain = verified_chain(fn, CONTRACTS['prepared_batch_base'])
                matches.append(dict(method='base.sample_tokens', source=chain))
        if len(matches) != 1:
            raise ValueError('B3_RUNNER_BASE_AMBIGUOUS')
        rows.extend(matches)
    return dict(protocol=protocol, status='SOURCE_PROVEN', checks=rows,
                qualification_granted=False, live_confirmation_required=True)
