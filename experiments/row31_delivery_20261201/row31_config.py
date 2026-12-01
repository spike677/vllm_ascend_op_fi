"""Delivery allowlist only; this helper grants no permission or qualification."""
import json
from pathlib import Path

def configuration(name):
    rows=json.loads(Path(__file__).with_name('configs.json').read_text(encoding='utf8'))['configs']
    if name not in rows:raise ValueError('ROW31_DELIVERY_VARIANT_NOT_INCLUDED')
    row=rows[name]
    assert row['mechanism'] in ('31.scale_transfer_break','31.dequant_requant_path')
    return row

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--variant',required=True);a=p.parse_args()
    print(json.dumps(configuration(a.variant),sort_keys=True))
