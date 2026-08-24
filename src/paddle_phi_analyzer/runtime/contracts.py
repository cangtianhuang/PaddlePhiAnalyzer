"""Internal contract model seam.

The concrete runtime value objects are grouped in ``contract_models`` so the
registry and execution code can depend on a smaller conceptual boundary.
"""

from .contract_models import *  # noqa: F401,F403
