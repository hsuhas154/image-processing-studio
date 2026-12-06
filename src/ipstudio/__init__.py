"""Image Processing Studio: classical image processing implemented from first principles."""

import logging

__version__ = "0.1.0"

# Library convention: emit nothing unless the application configures logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())
