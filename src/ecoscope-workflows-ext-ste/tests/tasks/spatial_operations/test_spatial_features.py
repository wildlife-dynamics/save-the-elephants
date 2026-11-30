"""Tests for ecoscope_workflows_ext_ste.tasks.spatial_operations._spatial_features.

Three functions are registered via `wt_registry.register()` (a no-op at
call time): `get_featureset`, `get_spatial_features`, `load_local_spatial_file`.

`get_featureset` / `get_spatial_features` talk to an `EarthRangerClient`,
which is a `Protocol` (see `ecoscope.platform.connections`) -- there is no
runtime isinstance/type enforcement, so a small fake client with a `_get`
method and a `server` attribute is enough to exercise the real query
dispatch logic (`FeatureSetQuery`, `FeatureTypeQuery`, `FeatureIdQuery`) and
the private `_apply_geo_style` styling path end-to-end.
"""

from typing import Any

import pytest


# --------------------------------------------------------------------------- #
# Fake EarthRanger client + canned data
# --------------------------------------------------------------------------- #
FEATURESETS = [
    {
        "id": "fs-boundaries",
        "name": "Boundaries",
        "types": [
            {"id": "t-cons", "name": "Conservancy"},
            {"id": "t-post", "name": "Ranger Post"},
        ],
    },
    {"id": "fs-empty", "name": "EmptySet", "types": []},
]

FEATURESET_DETAIL = {
    "fs-boundaries": {
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[36.0, -1.0], [36.1, -1.0], [36.1, -0.9], [36.0, -0.9], [36.0, -1.0]]],
                },
                "properties": {
                    "type_name": "Conservancy",
                    "title": "Alpha Conservancy",
                    "fill": "#3388ff",
                    "stroke": "#111111",
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [36.05, -0.95]},
                "properties": {
                    "type_name": "Ranger Post",
                    "title": "Post 1",
                    "image": "/static/icon.png",
                },
            },
        ]
    },
    "fs-empty": {"features": []},
}

FEATURECLASSES = [
    {"name": "Conservancy", "feature_set_id": "fs-boundaries"},
    {"name": "Unlinked Type", "feature_set_id": None},
]

FEATURE_DETAIL = {
    "feat-1": {
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [36.05, -0.95]},
                "properties": {"feature_type": "t-cons"},
            }
        ]
    },
}

DEFAULT_ROUTES: dict[str, Any] = {
    "featureset/": FEATURESETS,
    "featureset/fs-boundaries/": FEATURESET_DETAIL["fs-boundaries"],
    "featureset/fs-empty/": FEATURESET_DETAIL["fs-empty"],
    "featureclass/": FEATURECLASSES,
    "feature/feat-1/": FEATURE_DETAIL["feat-1"],
}


class FakeERClient:
    """Minimal stand-in for `EarthRangerClientProtocol`."""

    def __init__(self, routes: dict[str, Any] | None = None, server: str = "https://fake.pamdas.org"):
        self.routes = dict(DEFAULT_ROUTES if routes is None else routes)
        self.server = server

    def _get(self, path: str) -> Any:
        if path not in self.routes:
            raise AssertionError(f"FakeERClient: no route registered for {path!r}")
        return self.routes[path]


@pytest.fixture
def client() -> FakeERClient:
    return FakeERClient()
