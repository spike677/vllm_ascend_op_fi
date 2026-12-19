"""Reproduce isolated CPU projection comparisons using a reviewed wheel.

Run with python -I -B, the wheel path, CPU dependencies folder and wheel SHA256.
Only synthetic values are used. No server or Worker is started. Compare digests
by named case within the same CPU dependency environment.
"""
from pathlib import Path
import hashlib
import json
import os
import sys


def checksum(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def control():
    torch.set_num_threads(1)
    codes = torch.arange(-128, 128, dtype=torch.int8)
    comparisons = {}
    for gain in range(1, 256):
        observed = primitives.weight_requant(codes, gain=gain)
        assert torch.equal(observed, (codes.int() + gain).clamp(-128, 127).char())
        comparisons[f'int8.{gain}'] = checksum(observed)
    for invalid in (True, 0, -1, 96.0, 256):
        try:
            primitives.weight_requant(codes, gain=invalid)
        except ValueError:
            continue
        raise AssertionError('invalid gain was accepted')

    generator = torch.Generator().manual_seed(20261219)
    count = 0
    modes = ('shared_int8', 'requant_scale', 'previous', 'saturation',
             'transfer', 'requant', 'floor_fixed')
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for shape in ('vec', 'col'):
            for width in (4, 1280, 2048, 5120):
                for test in ('one', 'two', 'padding'):
                    spans = ((squeeze.Span('a', 0, 7),) if test == 'one' else
                             (squeeze.Span('a', 0, 2), squeeze.Span('b', 3 if test == 'padding' else 2, 7)))
                    x = (torch.randn((7, width), generator=generator) * 3).to(dtype)
                    x[0, :4] = torch.tensor([-2.5, -1.5, .5, 1.5])
                    scale = x.float().abs().amax(dim=1) / 127
                    scale[0] = 1.0
                    q = (x.float() / scale[:, None]).round().clamp(-128, 127).char()
                    if shape == 'col':
                        scale = scale[:, None]
                    if test == 'padding':
                        x[2] = float('nan')
                        scale[2] = float('nan')
                    original = [checksum(t) for t in (x, q, scale)]
                    for mode in modes:
                        entry, = [v for v in CONTRACTS.values() if v.mode == mode]
                        if mode in ('shared_int8', 'requant_scale'):
                            spec = squeeze.Squeeze(mode, entry.gain)
                            result, factor, reason = squeeze.transform(x, q, scale, spans, spec)
                        else:
                            spec = projection.Projection(mode, entry.gain)
                            result, factor, reason = projection.transform_projection(x, q, scale, spans, spec)
                        assert original == [checksum(t) for t in (x, q, scale)]
                        if test == 'padding':
                            assert checksum(result[2:3]) == checksum(q[2:3])
                            assert checksum(factor[2:3]) == checksum(scale[2:3])
                        if mode == 'shared_int8' and test == 'one':
                            assert reason == 'NOT_CO_SCHEDULED'
                        if mode == 'transfer':
                            assert checksum(q) == checksum(result)
                        name = f'{mode}.{dtype}.{shape}.{width}.{test}'
                        comparisons[name] = [entry.gain, checksum(result), checksum(factor), reason]
                        count += 1
    return dict(cases=count, results=comparisons, torch=str(torch.__version__))


if __name__ == '__main__':
    if not sys.flags.isolated or not __debug__ or len(sys.argv) != 4:
        raise SystemExit('Use python -I -B projection_wheel_control.py WHEEL CPU_DEPS SHA256')
    wheel = Path(sys.argv[1]).resolve(strict=True)
    deps = Path(sys.argv[2]).resolve(strict=True)
    if wheel.suffix != '.whl' or hashlib.sha256(wheel.read_bytes()).hexdigest() != sys.argv[3]:
        raise SystemExit('expected the original reviewed artifact')
    sys.path[:0] = [str(wheel), str(deps)]
    dll = Path(sys.executable).resolve().parents[1] / 'native/poppler/Library/bin'
    if os.name == 'nt' and dll.is_dir():
        dlls = os.add_dll_directory(str(dll))
    import torch
    from fault_injection.b3 import primitives, quant_squeeze as squeeze, service_projection as projection
    from fault_injection.b3 import service_catalogue
    CONTRACTS = service_catalogue.CONTRACTS
    for module in (primitives, squeeze, projection, service_catalogue):
        assert Path(module.__file__).is_relative_to(wheel), module.__file__
    print(json.dumps(control(), sort_keys=True))
