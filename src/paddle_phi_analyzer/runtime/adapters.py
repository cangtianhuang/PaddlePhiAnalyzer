"""Internal adapter registration seam.

Capability implementations live in :mod:`adapter_impl`; this module keeps
the registry's internal import stable while the implementation is split.
"""

from .adapter_impl import register_frontend_capabilities

__all__ = ['register_frontend_capabilities']
