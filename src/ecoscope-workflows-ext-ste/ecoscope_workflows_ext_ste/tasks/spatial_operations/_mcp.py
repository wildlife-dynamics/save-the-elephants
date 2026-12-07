from typing import cast
import geopandas as gpd
import pandas as pd
from wt_registry import register
from ecoscope.platform.annotations import AnyGeoDataFrame
from .._log import count, log


@register()
def compute_minimum_convex_polygon(
    gdf: AnyGeoDataFrame,
    planar_crs: str = "ESRI:102022",
) -> AnyGeoDataFrame:
    """
    Compute the Minimum Convex Polygon (MCP) of input geometries and its area.

    The MCP is computed in the given equal-area projection (`planar_crs`) so
    that the reported area is meaningful, then projected back to the input
    CRS for the output geometry. Non-point geometries are accepted; the
    convex hull is computed over all of their vertices.

    Args:
        gdf: Input GeoDataFrame with a CRS set.
        planar_crs: Equal-area projection used for the area calculation.
            Defaults to Africa Albers Equal Area.

    Returns:
        Single-row GeoDataFrame with the MCP polygon (in the input CRS),
        plus `area_m2` and `area_km2` columns. When the geometries cannot
        form a polygon (fewer than 3 unique vertices, or all vertices on one
        line) the result has the same columns and no rows, so a workflow
        skips the steps after it for that group instead of failing the run.

    Raises:
        ValueError: If `gdf` is empty, has no geometry column, has no CRS or
            contains no valid geometries.
    """
    if gdf.crs is None:
        raise ValueError("Input GeoDataFrame has no CRS set. Please assign a CRS before computing the MCP.")

    original_crs = gdf.crs
    valid = gdf[~gdf.geometry.is_empty & gdf.geometry.notnull()]
    if valid.empty:
        raise ValueError("Input GeoDataFrame is empty or contains no valid geometries.")

    projected = valid.to_crs(planar_crs)
    unioned = projected.geometry.union_all()

    # Count unique vertices across all geometries; MCP needs at least 3
    # non-collinear points to form a polygon.
    coords = set()
    for geom in getattr(unioned, "geoms", [unioned]):
        coords.update(geom.exterior.coords if geom.geom_type == "Polygon" else geom.coords)
    if len(coords) < 3:
        log("ranges", f"MCP: skipped, needs at least 3 unique points and got {len(coords)}")
        return _no_polygon(original_crs)

    convex_hull = unioned.convex_hull
    if convex_hull.geom_type != "Polygon":
        log("ranges", f"MCP: skipped, the {len(coords):,} points are on one line and enclose no area")
        return _no_polygon(original_crs)

    area_m2 = float(convex_hull.area)
    hull_in_original_crs = gpd.GeoSeries([convex_hull], crs=planar_crs).to_crs(original_crs).iloc[0]

    result_gdf = gpd.GeoDataFrame(
        {
            "area_m2": [area_m2],
            "area_km2": [area_m2 / 1e6],
        },
        geometry=[hull_in_original_crs],
        crs=original_crs,
    )
    log(
        "ranges",
        f"MCP: {area_m2 / 1e6:,.2f} km² from {count(len(valid), 'geometry', 'geometries')} "
        f"({len(coords):,} points, area measured in {planar_crs})",
    )
    return cast(AnyGeoDataFrame, result_gdf)


def _no_polygon(crs) -> AnyGeoDataFrame:
    """The MCP result for geometries that enclose no area: the usual columns, no rows."""
    empty = gpd.GeoDataFrame(
        {"area_m2": pd.Series(dtype="float64"), "area_km2": pd.Series(dtype="float64")},
        geometry=gpd.GeoSeries([], crs=crs),
        crs=crs,
    )
    return cast(AnyGeoDataFrame, empty)
