"""Attachment to an existing serving worker."""

from .config import FaultConfig
from .host import HostAdapter, WorkerFaultClient
from .endpoints import WorkerEndpoint, WorkerEndpointSet

__all__ = ['FaultConfig', 'HostAdapter', 'WorkerFaultClient',
           'WorkerEndpoint', 'WorkerEndpointSet', 'DemonCATWorkerExtension']


def __getattr__(name):
    # Census imports the legacy base through controller; keep this lazy to avoid
    # a package-initialization cycle and avoid importing optional measurement.
    if name=='DemonCATWorkerExtension':
        from .deployment_extension import DemonCATWorkerExtension
        return DemonCATWorkerExtension
    raise AttributeError(name)
