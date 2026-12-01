"""Written row21 spec using the existing exclusive v2 scale protocol.

This is a deployment adapter, not an authorization. The selected main scale is
actually read by QMM; its source-audited unused FP32 copy is invalidated for the
enabled interval and restored as the identical object by the shared provider.
"""
from external_weight_scale_v2_example import WeightScaleProvider
from fault_injection.engines.persistent_parameters import transform,backup_bytes,BACKUP_LIMIT_BYTES


class Row21Provider(WeightScaleProvider):
    maximum_backup_bytes=BACKUP_LIMIT_BYTES
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Original lease backup, expected-value snapshot, replacement working
        # copy, plus the separately held FP32 derived backup.
        self.total_reserved_bytes=backup_bytes([self.scale,self.scale,self.scale,self.derived])

    def replacement(self):return transform(self.scale,'parameter_perturb')

    def query(self,**kwargs):
        result=super().query(**kwargs)
        result.update(named_variant='scale_add_0p001',reserved_backup_bytes=self.total_reserved_bytes,
            class_name='W.perturb',reader_count_basis='actual_qmm_calls',write_count_basis='persistent_region_writes')
        return result
