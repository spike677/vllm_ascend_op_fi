"""New mechanisms only: immutable deployment options, never an admission grant."""
from dataclasses import dataclass
import math

MECHANISMS = ('31.scale_transfer_break', '31.dequant_requant_path', '34.shape_splitk_cast')


@dataclass(frozen=True)
class QuantRowsOptions:
    mechanism: str
    mode: str = 'pertoken_stale'
    target_layers: tuple = ()
    target_count: int = 3
    token_count: int = 201
    target_occurrence: object = 'all_matching'
    splits: int = 4
    partial_dtype: str = 'fp16'
    order: str = 'reverse'
    requant_scale_source: str = 'input_scale'
    strength: float = 1.0

    def __post_init__(self):
        if self.mechanism not in MECHANISMS:
            raise ValueError('QUANT_ROWS_UNKNOWN_MECHANISM')
        if self.mode not in ('pertoken_stale', 'weight_scale_mismatch'):
            raise ValueError('QUANT_ROWS_UNKNOWN_OR_UNPROVEN_MODE')
        if (type(self.target_layers) is not tuple or any(type(x) is not str or not x for x in self.target_layers)
                or len(set(self.target_layers)) != len(self.target_layers)):
            raise ValueError('QUANT_ROWS_EXPLICIT_UNIQUE_LAYER_NAMES_REQUIRED')
        if any(type(v) is not int or v < 1 for v in (self.target_count, self.token_count, self.splits)):
            raise ValueError('QUANT_ROWS_POSITIVE_BOUND_REQUIRED')
        if self.target_occurrence != 'all_matching' and (type(self.target_occurrence) is not int or self.target_occurrence < 1):
            raise ValueError('QUANT_ROWS_OCCURRENCE_INVALID')
        if self.partial_dtype not in ('fp16', 'fp32') or self.order not in ('reverse', 'interleaved'):
            raise ValueError('QUANT_ROWS_ARITHMETIC_UNSUPPORTED')
        if self.requant_scale_source not in ('input_scale', 'stale_previous_call'):
            raise ValueError('REQUANT_UNKNOWN_SCALE_SOURCE')
        if type(self.strength) not in (int, float) or not math.isfinite(self.strength) or self.strength <= 0:
            raise ValueError('REQUANT_POSITIVE_FINITE_STRENGTH_REQUIRED')

    def matches(self, layer, rows, occurrence):
        if self.target_layers and layer not in self.target_layers:
            return False, 'LAYER_NOT_SELECTED'
        if self.mechanism == '34.shape_splitk_cast':
            if rows != self.token_count:
                return False, 'TOKEN_COUNT_NOT_MATCHED'
            if self.target_occurrence != 'all_matching' and occurrence != self.target_occurrence:
                return False, 'OCCURRENCE_NOT_MATCHED'
        return True, None
