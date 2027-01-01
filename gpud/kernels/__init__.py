"""Importing this package registers every kernel with gpud.registry.KERNELS."""
from . import linalg  # noqa: F401
try:
    from . import grids  # noqa: F401
except ImportError:
    pass
try:
    from . import typed  # noqa: F401
except ImportError:
    pass
try:
    from . import games  # noqa: F401
except ImportError:
    pass
try:
    from . import text  # noqa: F401
except ImportError:
    pass
