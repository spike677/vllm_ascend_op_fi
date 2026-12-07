"""Fixed-input CPU/NPU diagnostic; no model, admission or reference changes."""
import hashlib
import inspect
import json
import pathlib
import sys

import torch
import torch_npu  # noqa: F401
from fault_injection.b3.vision import quant2


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main(output):
    generator = torch.Generator(device='cpu').manual_seed(42)
    inputs = [
        torch.tensor([[-4., -2., -1., -0., 0., 1., 2., 4.]], dtype=torch.bfloat16),
        torch.randn((23, 5120), generator=generator).to(torch.bfloat16),
        torch.randn((1, 5120), generator=generator).to(torch.bfloat16),
        torch.zeros((1, 5120), dtype=torch.bfloat16),
    ]
    rows = []
    for device in range(2):
        torch.npu.set_device(device)
        for index, value in enumerate(inputs):
            expected = quant2(value, 1)
            actual = quant2(value.to('npu:' + str(device)), 1).cpu()
            different = actual.view(torch.int16) != expected.view(torch.int16)
            zero_only = different & (actual == 0) & (expected == 0)
            positions = different.flatten().nonzero().flatten()[:32]
            normalized = torch.where(expected == 0, torch.zeros_like(expected), expected)
            rows.append(dict(device=device, case=index, shape=list(value.shape),
                input_sha256=digest(value), actual_sha256=digest(actual), reference_sha256=digest(expected),
                zero_normalized_reference_sha256=digest(normalized),
                differing_words=int(different.sum()), signed_zero_words=int(zero_only.sum()),
                nonzero_differences=int((different & ~zero_only).sum()),
                first_differences=[dict(index=int(p), input=float(value.flatten()[p]),
                    actual_word=int(actual.view(torch.int16).flatten()[p]),
                    reference_word=int(expected.view(torch.int16).flatten()[p])) for p in positions]))
    path = pathlib.Path(inspect.getsourcefile(quant2))
    document = dict(status='DIAGNOSTIC_ONLY', product_changed=False, reference_changed=False,
        formal_acceptance=False, torch_version=torch.__version__, torch_npu_version=torch_npu.__version__,
        source_path=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), results=rows)
    pathlib.Path(output).write_text(json.dumps(document, indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), differing_words=sum(r['differing_words'] for r in rows),
        nonzero_differences=sum(r['nonzero_differences'] for r in rows), formal_acceptance=False)))


if __name__ == '__main__':
    main(sys.argv[1])
