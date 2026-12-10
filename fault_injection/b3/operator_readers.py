"""Operator-dimension families; a family never matches by substring.

The fused residual/norm schema below was already reviewed by C02. Keeping
its data here lets daily consumption reuse the classification without loading
the optional contract observer or granting a source/qualification PASS.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ReaderFamily:
    category: str
    schemas: tuple
    numeric_arguments: tuple
    existing_names: tuple = ()


RESIDUAL_ADD_NORM = ReaderFamily(
    category='residual_add_norm',
    schemas=('_C_ascend::npu_add_rms_norm_bias(Tensor x1, Tensor x2, Tensor gamma, Tensor? beta=None, float epsilon=9.9999999999999995e-07) -> (Tensor y, Tensor rstd, Tensor x)',),
    numeric_arguments=('x1', 'x2', 'gamma', 'beta'),
    # This name was already a daily numerical reader before the family split.
    existing_names=('npu::npu_add_rms_norm',),
)
FAMILIES = (RESIDUAL_ADD_NORM,)


def family(schema):
    name = getattr(schema, 'name', schema if isinstance(schema, str) else None)
    text = str(schema)
    for item in FAMILIES:
        if text in item.schemas or name in item.existing_names:
            return item
    return None
