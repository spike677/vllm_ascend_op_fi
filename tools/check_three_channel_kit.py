"""Exercise exported read-only channels inside the actual image, without NPU."""
import hashlib
import json
from pathlib import Path
import sys
import types
import torch

from dcatpfi_contract_survey.three_channel_observer import ThreeChannelObserver
from dcatpfi_contract_survey.readonly_api_profile import targets


class Model(torch.nn.Module):
    def forward(self, x):
        return x + 1

    def compute_logits(self, x):
        return x * 2

    @property
    def quant_method(self):
        raise AssertionError('PROPERTY_GETTER_MUST_NOT_RUN')


class Runner:
    def __init__(self):
        self.model = Model()
        self.input_batch = types.SimpleNamespace(req_ids=['r'], req_id_to_index={'r': 0})

    def execute_model(self, scheduler_output):
        return self.model(scheduler_output.x)

    def sample_tokens(self, x):
        return self.model.compute_logits(x)


def main():
    runner = Runner()
    points, missing = targets(runner.model)
    probe = types.SimpleNamespace(apply=lambda x: torch.round(x))
    library = torch.library.Library('dcat_readonly_check', 'DEF')
    library.define('opaque(Tensor x) -> Tensor')
    library.impl('opaque', lambda x: probe.apply(x), 'CPU')
    request = types.SimpleNamespace(x=torch.ones(1, 8), num_scheduled_tokens={'r': 1})
    baseline = runner.sample_tokens(runner.execute_model(request))
    rng = torch.get_rng_state().clone()
    observer = ThreeChannelObserver(runner.model, runner, rank=0,
        api_targets=points + [(probe, 'apply', 'probe.apply')])
    observer.install()
    try:
        actual = runner.sample_tokens(runner.execute_model(request))
        with observer.scope('execute_model', (), {}):
            rounded = torch.ops.dcat_readonly_check.opaque(torch.tensor([1.2, 2.7]))
    finally:
        observer.remove()
    page = observer.page(0, 256)
    assert page['complete'], page
    assert torch.equal(actual, baseline) and torch.equal(rng, torch.get_rng_state())
    assert torch.equal(rounded, torch.tensor([1., 3.]))
    assert all(page['channels'].get(k, 0) for k in ('module_hook', 'dispatch', 'python_api_wrapper'))
    inner = [e for e in page['events'] if e.get('name') == 'aten::round']
    assert len(inner) == 1 and inner[0]['parent_api_call'] is not None
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in runner.model.modules())
    assert not any(n == 'fault_injection' or n.startswith('fault_injection.') for n in sys.modules)
    result = dict(status='PASSED', checks=['standalone capture', 'opaque inner call once',
        'same output and RNG', 'no property execution', 'owned bindings removed', 'no injection imports'],
        channels=page['channels'], unresolved_namespaces=len(missing), device='CPU', npu_used=False,
        kit_manifest_sha256=hashlib.sha256(Path('/kit/manifest.json').read_bytes()).hexdigest())
    Path('/output/check.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
