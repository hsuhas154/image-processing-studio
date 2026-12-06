import sys

from ipstudio.core.memory import configure_allocator


def test_configure_allocator_is_idempotent():
    first = configure_allocator()
    assert configure_allocator() == first
    if sys.platform.startswith("linux"):
        assert first is True
