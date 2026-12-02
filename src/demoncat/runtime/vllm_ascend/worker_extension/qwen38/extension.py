"""Installed Worker extension. Trust is bound locally by the deployment."""
from .kv_pages import KVProductExtension
from .bootstrap import bind, configure, control


def configure_qwen38_bootstrap(worker, *, authority, operator, options, persistent_operator=None):
    bind(worker, authority=authority, product_operator=operator,
         persistent_operator=persistent_operator or operator)
    return configure(worker, options, operator=operator)


class Qwen38PersistentExtension(KVProductExtension):
    def demoncat_qwen38_control(self, action, payload, operator):
        return control(self, action, payload, operator=operator)
