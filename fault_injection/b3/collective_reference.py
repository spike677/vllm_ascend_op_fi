"""CPU reference with a measured backend round-to-zero sign convention.

The synthetic probe runs before capture and never uses model operands or RNG.
Actual communication operands are still compared byte for byte. This changes
neither quant2 nor the fault's parameters or distributed call.
"""
import torch
from torch.utils._python_dispatch import _disable_current_modes

from .foundation_binding import require
from .sampling_contract_observer import digest
from .environment import fingerprint


def reference(value, policy):
    require(value.device.type == 'cpu' and policy in ('signed_zero', 'positive_zero'),
            'COLLECTIVE_REFERENCE_POLICY')
    scale = value.float().abs().amax()
    safe = torch.where(scale == 0, torch.ones_like(scale), scale)
    rounded = torch.round(value.float() / safe)
    if policy == 'positive_zero':
        rounded = torch.where(rounded == 0, torch.zeros_like(rounded), rounded)
    return (rounded.clamp(-1, 1) * scale).to(value.dtype)


def fixture():
    return torch.tensor([[-4., -3., -2., -1., -0., 0., 1., 2., 3., 4.]], dtype=torch.bfloat16)


def classify(value, actual):
    require(value.device.type == actual.device.type == 'cpu' and actual.shape == value.shape
            and actual.dtype == value.dtype == torch.bfloat16, 'COLLECTIVE_PROBE_LAYOUT')
    hashes = {policy:digest(reference(value, policy)) for policy in ('signed_zero', 'positive_zero')}
    require(len(set(hashes.values())) == 2, 'COLLECTIVE_PROBE_AMBIGUOUS')
    matches = [policy for policy, sha in hashes.items() if sha == digest(actual)]
    require(len(matches) == 1, 'COLLECTIVE_BACKEND_ROUND_SEMANTICS_UNPROVEN')
    result = dict(policy=matches[0], input_sha256=digest(value), output_sha256=digest(actual),
                  reference_sha256=hashes, model_operand_used=False)
    return dict(result, sha256=fingerprint(result))


def observe_policy(device):
    from .vision import quant2
    with _disable_current_modes():
        value = fixture()
        actual = quant2(value.to(device), 1).cpu()
        return classify(value, actual)
