"""Dispatch parameter queries to their scientific product access modules."""
from oceanlens.noaa import fetch_noaa_observations
from oceanlens.chlorophyll_archive import filter_chlorophyll_archive
from oceanlens.salinity import fetch_salinity_observations


def fetch_parameter_observations(parameter, start_date, end_date, region_bboxes, *, http_get=None,
                                archive_path=None):
    if parameter == "chlorophyll_a":
        # Queries remain fully offline; the remote fetcher is used only by the
        # explicit archive-preparation command, never by this application path.
        if archive_path is None:
            return filter_chlorophyll_archive(start_date, end_date, list(region_bboxes) or None)
        return filter_chlorophyll_archive(start_date, end_date, list(region_bboxes) or None, path=archive_path)
    fetchers = {
        "sea_surface_temperature": fetch_noaa_observations,
        "sea_water_salinity": fetch_salinity_observations,
    }
    try:
        fetcher = fetchers[parameter]
    except KeyError as exc:
        raise ValueError(f"Unsupported oceanographic parameter: {parameter}") from exc
    if http_get is None:
        return fetcher(start_date, end_date, region_bboxes)
    return fetcher(start_date, end_date, region_bboxes, http_get=http_get)
