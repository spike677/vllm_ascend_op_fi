"""C11 observations at the existing natural-base/private-view boundary."""
from .attention_contracts import AttentionContracts
from .attention_alias_observer import AliasProfile

NAME='b3.row15.alias_write_loss'


class AliasContracts(AttentionContracts):
    target_name=NAME

    def begin(self,phase):
        value=super().begin(phase)
        if phase=='fault':
            try:
                wrappers=[(site,module.impl,module.impl.forward) for site,module in self.runtime.target_cache[NAME]]
                self.observer.alias_profile=AliasProfile(self.observer,self.runtime,wrappers)
            except BaseException:
                self.observer.remove();self.observer=None;raise
        return value
