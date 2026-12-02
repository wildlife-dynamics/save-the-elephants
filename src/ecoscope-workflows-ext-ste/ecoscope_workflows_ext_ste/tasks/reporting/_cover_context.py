from wt_registry import register
from typing import Any, Dict, Mapping
from .._log import log

# create_context_page and prepare_cover_metadata are in ext-custom
# (tasks/results/_context_page.py). ext-mep still imports this helper from here.
from ecoscope_workflows_ext_custom.tasks.results._context_page import (  # noqa: F401
    get_image_dimensions_from_pixels,
)


@register()
def build_extra_fields(fields: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Package arbitrary report-specific values into an `extra_fields` dict.

    `fields` is a mapping of name -> value; each caller supplies whatever
    fields apply to its report. Values are stringified (None preserved).
    """
    result = {key: (None if value is None else str(value)) for key, value in fields.items()}
    log("report", f"extra report fields: {', '.join(result) or 'none'}")
    return result
