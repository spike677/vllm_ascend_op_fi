"""Explicit generic names, safe for the host CLI without tensor libraries."""
MODES = {
    'weight': ('bitflip_sign', 'zero', 'random', 'precision'),
    'activation': ('bitflip_sign', 'bitflip_exponent', 'zero', 'nan', 'inf', 'random', 'precision'),
    'kv': ('bitflip_sign', 'bitflip_exponent', 'zero', 'nan', 'random', 'precision'),
    'logits': ('nan', 'inf', 'random'),
}
