"""Tests for ecoscope_workflows_ext_ste.tasks.reporting._cover_context.

create_context_page, prepare_cover_metadata and get_image_dimensions_from_pixels
are in ext-custom now and tested there; this covers build_extra_fields.
"""

from __future__ import annotations

from ecoscope_workflows_ext_ste.tasks.reporting._cover_context import build_extra_fields


class TestBuildExtraFields:
    def test_stringifies_values(self):
        result = build_extra_fields({"count": 3, "ratio": 1.5, "flag": True})
        assert result == {"count": "3", "ratio": "1.5", "flag": "True"}

    def test_preserves_none(self):
        result = build_extra_fields({"missing": None, "present": "value"})
        assert result["missing"] is None
        assert result["present"] == "value"

    def test_empty_mapping(self):
        assert build_extra_fields({}) == {}

    def test_already_string_values_pass_through(self):
        result = build_extra_fields({"title": "Report"})
        assert result["title"] == "Report"
