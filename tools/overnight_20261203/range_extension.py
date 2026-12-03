"""Dedicated night harness extension; no changes to released kit or Worker."""
import os
from kit_extension import KitExtension


class RangeExtension(KitExtension):
    def kit_control(self, action, options):
        if action == 'configure' and os.environ.get('NIGHT_PROFILE') == 'b8':
            try:
                if os.environ.get('KIT_TRUSTED_DEDICATED') != '1':
                    raise PermissionError('KIT_DEDICATED_BOOTSTRAP_REQUIRED')
                from range_batch_bootstrap import configure
                return configure(self, options)
            except Exception as error:
                return dict(rank=self.rank, status='REFUSED',
                            error_type=type(error).__name__, reason=str(error))
        return super().kit_control(action, options)
