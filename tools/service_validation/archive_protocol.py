"""Explicit, process-local compatibility for the pre-manifest CPU archives."""
from contextlib import contextmanager
import os

def collection_label(name):
    """Translate only for the existing collection files, never for service selection."""
    from dcatpfi_tools import service_dedicated_worker as worker
    if not hasattr(worker, 'local_family'):
        return worker.selected_local(name)
    return Archive.local_label(worker.local_family(name))


class Archive:
    discovery_port = 19729

    @staticmethod
    def local_label(family):
        return family if family in (None, 'visual') else 'q4-dp-' + family

    def __call__(self, *, label):
        value=os.environ.get('DCAT_DEDICATED_TASK')
        if not label and value and value.startswith('q4-dp-'):
            return value.removeprefix('q4-dp-')
        return value

    def collection(self, rows):
        from .paired_accept import collection_row
        return [collection_row(row) for row in rows]


@contextmanager
def legacy_profiles():
    """Do not export the historical selector to a server or a subprocess."""
    from dcatpfi_tools import service_dedicated_worker as worker
    token=worker._archive.set(Archive())
    try:
        yield
    finally:
        worker._archive.reset(token)
