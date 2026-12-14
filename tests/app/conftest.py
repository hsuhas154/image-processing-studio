"""Keep page tests independent of each other."""

import pytest


@pytest.fixture(autouse=True)
def _restore_image_sources():
    """Undo the fake image sources that page scripts install.

    ``AppTest`` scripts run in this process, so a page script that replaces a view's
    ``select_image_source`` would otherwise feed its fake image to every later test.
    """
    pytest.importorskip("streamlit")
    from ipstudio.app.components import select_image_source
    from ipstudio.app.views import (
        features,
        frequency_domain,
        image_fusion,
        pan_sharpening,
        restoration,
        spatial_domain,
    )

    yield
    pages = (features, frequency_domain, image_fusion, pan_sharpening, restoration, spatial_domain)
    for view in pages:
        view.select_image_source = select_image_source
