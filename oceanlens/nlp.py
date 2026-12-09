"""Natural-language query parsing for OceanLens."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
import calendar
import re
from typing import Any

import spacy
from spacy.pipeline import EntityRuler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

REFERENCE_DATE = date.today()
LOCATIONS = {
    "pacific": "Pacific Ocean", "pacific ocean": "Pacific Ocean",
    "atlantic": "Atlantic Ocean", "atlantic ocean": "Atlantic Ocean",
    "indian": "Indian Ocean", "indian ocean": "Indian Ocean",
    "arctic": "Arctic Ocean", "arctic ocean": "Arctic Ocean",
    "southern": "Southern Ocean", "southern ocean": "Southern Ocean",
    "india": "India", "republic of india": "India",
    "australia": "Australia", "commonwealth of australia": "Australia",
    "japan": "Japan", "indonesia": "Indonesia", "china": "China",
    "brazil": "Brazil", "new zealand": "New Zealand",
}
REGION_BBOXES = {
    # Geographic extents are approximate rectangles, not political/coastline masks.
    "India": {"lat_min": 6.5, "lat_max": 37.2, "lon_min": 68.1, "lon_max": 97.4},
    "Australia": {"lat_min": -44.0, "lat_max": -10.0, "lon_min": 112.9, "lon_max": 153.7},
    "Japan": {"lat_min": 20.4, "lat_max": 45.6, "lon_min": 122.9, "lon_max": 154.0},
    "Indonesia": {"lat_min": -11.0, "lat_max": 6.1, "lon_min": 94.7, "lon_max": 141.0},
    "China": {"lat_min": 18.1, "lat_max": 53.6, "lon_min": 73.5, "lon_max": 134.8},
    "Brazil": {"lat_min": -33.8, "lat_max": 5.3, "lon_min": -74.0, "lon_max": -34.8},
    "New Zealand": {"lat_min": -47.3, "lat_max": -34.4, "lon_min": 166.4, "lon_max": 178.6},
    # Broad hydrographic extents; exact ocean boundaries require polygon data.
    "Pacific Ocean": {"lat_min": -70.0, "lat_max": 65.0, "lon_min": 120.0, "lon_max": 290.0},
    "Atlantic Ocean": {"lat_min": -70.0, "lat_max": 70.0, "lon_min": 290.0, "lon_max": 20.0},
    "Indian Ocean": {"lat_min": -60.0, "lat_max": 30.0, "lon_min": 20.0, "lon_max": 120.0},
    "Arctic Ocean": {"lat_min": 66.0, "lat_max": 90.0, "lon_min": 0.0, "lon_max": 360.0},
    "Southern Ocean": {"lat_min": -90.0, "lat_max": -60.0, "lon_min": 0.0, "lon_max": 360.0},
}
OPERATIONS = {"average": "average", "mean": "average", "typical": "average", "maximum": "maximum",
              "max": "maximum", "highest": "maximum", "warmest": "maximum", "hottest": "maximum",
              "minimum": "minimum", "min": "minimum", "lowest": "minimum", "coldest": "minimum",
              "trend": "trend", "compare": "compare", "comparison": "compare", "contrast": "compare"}
PARAMETER_ALIASES = {
    "sea_surface_temperature": ["sea surface temperature", "sea surface temperatures", "sea surface temp", "sea surface temps", "surface temperature", "surface temperatures", "surface temp", "ocean temperature", "ocean temperatures", "ocean temp", "sea temperature", "sea temperatures", "water temperature", "water temperatures", "sst", "temperature", "temperatures"],
    "chlorophyll_a": ["chlorophyll-a", "chlorophyll a", "chlorophyll", "chl-a", "chla"],
    "sea_water_salinity": ["sea-water salinity", "sea water salinity", "sea surface salinity", "ocean salinity", "water salinity", "salinity", "sss"],
}
PARAMETER_UNITS = {"sea_surface_temperature": "°C", "chlorophyll_a": "mg m⁻³", "sea_water_salinity": "1e-3"}

# Small labeled corpus, intentionally transparent and retrained at import so the
# classifier is independently usable without a serialized model artifact.
TRAINING_DATA = [
    ("What is the average sea temperature", "average"), ("Find the mean SST", "average"),
    ("Calculate average ocean temperature", "average"), ("Show mean sea surface temperature", "average"),
    ("What was the highest temperature", "maximum"), ("Find maximum SST", "maximum"),
    ("Show the max ocean temperature", "maximum"), ("Where was temperature warmest", "maximum"),
    ("What was the lowest sea temperature", "minimum"), ("Find minimum SST", "minimum"),
    ("Show min ocean temperature", "minimum"), ("Where was the coldest water", "minimum"),
    ("Show temperature trend over time", "trend"), ("How has SST changed", "trend"),
    ("Plot ocean temperature trend", "trend"), ("Show warming over time", "trend"),
    ("Compare regions by temperature", "compare"), ("Compare Pacific and Atlantic SST", "compare"),
    ("Which region is warmer", "compare"), ("Regional comparison of sea temperature", "compare"),
    ("Give me a typical SST value", "average"), ("Summarize mean ocean temperatures", "average"),
    ("What is the usual sea surface temperature", "average"),
    ("Calculate the central sea temperature estimate", "average"),
    ("Report mean surface water temperatures", "average"),
    ("Determine the normal ocean temperature", "average"),
    ("What is the typical temperature of open ocean waters", "average"),
    ("Show the peak SST reading", "maximum"), ("Find the warmest sea surface temperature", "maximum"),
    ("Display the hottest ocean temperature", "maximum"),
    ("Find the top sea temperature reading", "maximum"),
    ("Which sea is hottest", "maximum"), ("Find a peak ocean surface value", "maximum"),
    ("Identify warmest conditions by SST", "maximum"),
    ("Find the coldest SST reading", "minimum"), ("Show the lowest surface temperature", "minimum"),
    ("Where is ocean temperature coolest", "minimum"),
    ("Find minimum sea temperature", "minimum"),
    ("Where is SST at its coolest", "minimum"), ("Report the lowest ocean temperature value", "minimum"),
    ("Which region has the chillest surface", "minimum"),
    ("Track how SST changes across dates", "trend"), ("Did the ocean warm over time", "trend"),
    ("How did sea temperatures evolve", "trend"),
    ("Observe SST evolution over time", "trend"),
    ("Plot temperature progression by date", "trend"),
    ("Monitor sea temperature over the full record", "trend"),
    ("Measure ocean warming across the years", "trend"),
    ("Estimate the change in SST over time", "trend"),
    ("Calculate sea temperature change from dates", "trend"),
    ("Trace surface heat evolution over the timeline", "trend"),
    ("Contrast two ocean regions", "compare"), ("Rank regions by sea temperature", "compare"),
    ("How do temperatures differ between regions", "compare"),
    ("Compare temperature values across ocean basins", "compare"),
    ("Compare SST between two locations", "compare"),
    ("Show the difference between basin averages", "compare"),
    ("Order the regional temperature means", "compare"),
    ("Assess which of two regions is warmer", "compare"),
]

def train_intent_classifier() -> Pipeline:
    texts, labels = zip(*TRAINING_DATA)
    model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
                      ("classifier", LogisticRegression(max_iter=1000, random_state=7))])
    model.fit(texts, labels)
    return model

INTENT_MODEL = train_intent_classifier()

def make_nlp() -> Any:
    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler", config={"phrase_matcher_attr": "LOWER", "overwrite_ents": True})
    patterns = []
    for alias in LOCATIONS:
        patterns.append({"label": "LOCATION", "pattern": alias})
    for parameter, phrases in PARAMETER_ALIASES.items():
        for phrase in phrases:
            patterns.append({"label": "PARAMETER", "pattern": phrase, "id": parameter})
    for phrase in sorted(set(OPERATIONS) | {"mean", "warmest", "coldest", "warming", "changed"}):
        patterns.append({"label": "OPERATION", "pattern": phrase})
    ruler.add_patterns(patterns)
    return nlp

NLP = make_nlp()

@dataclass
class OceanQuery:
    text: str
    intent: str
    parameter: str = "sea_surface_temperature"
    locations: list[str] | None = None
    start_date: str | None = None
    end_date: str | None = None
    operation: str = "average"
    region_bboxes: dict[str, dict[str, float]] | None = None
    geography_method: str = "approximate_bbox"

    def validate(self) -> "OceanQuery":
        if self.intent not in {"average", "maximum", "minimum", "trend", "compare", "regional_comparison"}:
            raise ValueError(f"Unsupported intent: {self.intent}")
        if self.operation not in {"average", "maximum", "minimum", "trend", "compare"}:
            raise ValueError(f"Unsupported operation: {self.operation}")
        if self.parameter not in PARAMETER_ALIASES:
            raise ValueError("Supported parameters are sea surface temperature, chlorophyll-a, and sea-water salinity")
        if self.geography_method not in {"approximate_bbox", "polygon"}:
            raise ValueError("Unsupported geographic filtering method")
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("Start date must not be after end date")
        if self.locations:
            for location in self.locations:
                if location not in REGION_BBOXES:
                    raise ValueError(f"No geographic bounding box is configured for {location!r}")
        if self.region_bboxes:
            required = {"lat_min", "lat_max", "lon_min", "lon_max"}
            for name, box in self.region_bboxes.items():
                if set(box) != required:
                    raise ValueError(f"Bounding box for {name!r} must include latitude and longitude minima/maxima")
                if not (-90 <= box["lat_min"] <= box["lat_max"] <= 90):
                    raise ValueError(f"Invalid latitude bounds for {name!r}")
                if not (-180 <= box["lon_min"] <= 360 and -180 <= box["lon_max"] <= 360):
                    raise ValueError(f"Invalid longitude bounds for {name!r}")
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def normalize_dates(text: str, reference: date = REFERENCE_DATE) -> tuple[str | None, str | None]:
    """Normalize common explicit and relative date phrases to ISO dates."""
    t = text.lower()
    iso = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", t)
    if iso:
        try:
            parsed = date.fromisoformat(iso.group(0))
        except ValueError as exc:
            raise ValueError(f"Invalid calendar date: {iso.group(0)}") from exc
        return parsed.isoformat(), parsed.isoformat()
    year_range = re.search(r"\b(?:between|from)\s+(19\d{2}|20\d{2})\s+(?:and|through|to|until)\s+(19\d{2}|20\d{2})\b", t)
    if year_range:
        first, last = map(int, year_range.groups())
        if first > last:
            raise ValueError("The first year must not be after the last year.")
        return f"{first}-01-01", f"{last}-12-31"
    month_names = "january|february|march|april|may|june|july|august|september|october|november|december"
    month_range = re.search(rf"\b(?:between|from)\s+({month_names})\s+(?:and|through|to|until)\s+({month_names})\s+(20\d{{2}})\b", t)
    if month_range:
        from datetime import datetime
        first = datetime.strptime(month_range.group(1).title(), "%B").month
        last = datetime.strptime(month_range.group(2).title(), "%B").month
        year = int(month_range.group(3))
        if first > last:
            raise ValueError("The first month must not be after the last month in that year.")
        return f"{year}-{first:02d}-01", f"{year}-{last:02d}-{calendar.monthrange(year, last)[1]:02d}"
    month_day_range = re.search(rf"\b({month_names})\s+(\d{{1,2}})\s*(?:-|to|through)\s*(\d{{1,2}}),?\s+(20\d{{2}})\b", t)
    if month_day_range:
        from datetime import datetime
        month_number = datetime.strptime(month_day_range.group(1).title(), "%B").month
        year, first_day, last_day = int(month_day_range.group(4)), int(month_day_range.group(2)), int(month_day_range.group(3))
        try:
            first = date(year, month_number, first_day)
            last = date(year, month_number, last_day)
        except ValueError as exc:
            raise ValueError("The requested month/day range is not a valid calendar range.") from exc
        if first > last:
            raise ValueError("The first date must not be after the last date.")
        return first.isoformat(), last.isoformat()
    month = re.search(rf"\b({month_names})\s+(20\d{{2}})\b", t)
    if month:
        from datetime import datetime
        idx = datetime.strptime(month.group(1).title(), "%B").month
        y = int(month.group(2))
        return f"{y}-{idx:02d}-01", f"{y}-{idx:02d}-{calendar.monthrange(y, idx)[1]:02d}"
    m = re.search(r"\b(last|past|previous)\s+(\d+)\s+years?\b", t)
    if m:
        n = int(m.group(2))
        try:
            start = reference.replace(year=reference.year - n)
        except ValueError:  # February 29 on a non-leap target year.
            start = reference.replace(year=reference.year - n, day=28)
        return start.isoformat(), reference.isoformat()
    if re.search(r"\b(last|previous)\s+year\b", t):
        y = reference.year - 1
        return f"{y}-01-01", f"{y}-12-31"
    if re.search(r"\b(this|current)\s+year\b", t):
        return f"{reference.year}-01-01", reference.isoformat()
    m = re.search(r"\b(last|past|previous)\s+(\d+)\s+months?\b", t)
    if m:
        count = int(m.group(2))
        total_month = reference.year * 12 + reference.month - 1 - count
        year, month = divmod(total_month, 12)
        day_of_month = min(reference.day, calendar.monthrange(year, month + 1)[1])
        return date(year, month + 1, day_of_month).isoformat(), reference.isoformat()
    m = re.search(r"\b(last|past|previous)\s+(\d+)\s+days?\b", t)
    if m:
        count = int(m.group(2))
        if count < 1:
            raise ValueError("A relative date range must include at least one day.")
        return (reference - timedelta(days=count - 1)).isoformat(), reference.isoformat()
    year = re.search(r"\b(19\d{2}|20\d{2})\b", t)
    if year:
        y = int(year.group(1))
        return f"{y}-01-01", f"{y}-12-31"
    return None, None


def extract_entities(text: str, reference_date: date | None = None) -> dict[str, Any]:
    """Return normalized location, parameter, and temporal entities."""
    doc = NLP(text)
    locations = []
    parameters = []
    operations = []
    for ent in doc.ents:
        if ent.label_ == "LOCATION":
            location = LOCATIONS.get(ent.text.lower())
            if location and location not in locations:
                locations.append(location)
        elif ent.label_ == "PARAMETER":
            parameter = ent.ent_id_ or "sea_surface_temperature"
            if parameter not in parameters:
                parameters.append(parameter)
        elif ent.label_ == "OPERATION":
            operation = OPERATIONS.get(ent.text.lower())
            if operation and operation not in operations:
                operations.append(operation)
    if not parameters and re.search(r"\b(warm(?:er|est|ing)?|cool(?:er|est|ing)?|cold(?:er|est)?|heat)\b", text, re.I):
        parameters.append("sea_surface_temperature")
    start, end = normalize_dates(text, reference_date or date.today())
    return {"locations": locations, "parameters": parameters, "operations": operations,
            "start_date": start, "end_date": end}

def parse_query(text: str, reference_date: date | None = None) -> OceanQuery:
    if not text or not text.strip():
        raise ValueError("Enter an ocean temperature question.")
    if not re.search(r"\b(ocean|sea|sst|temperature|temperatures|regional|region|regions|water|salinity|chlorophyll|chla|chl-a)\b", text, re.I):
        raise ValueError("I couldn't identify an oceanographic question. Try asking about SST, chlorophyll-a, salinity, or a region.")
    entities = extract_entities(text, reference_date)
    detected_locations = entities["locations"]
    operation_mentions = entities["operations"]
    if len(entities["parameters"]) > 1:
        raise ValueError("Ask about one parameter at a time (SST, chlorophyll-a, or salinity).")
    if re.search(r"\b(wave height|wind speed|dissolved oxygen|acidity|pH)\b", text, re.I):
        raise ValueError("OceanLens supports SST, chlorophyll-a, and sea-water salinity only.")
    if not entities["parameters"]:
        raise ValueError("Specify sea surface temperature (SST), chlorophyll-a, or sea-water salinity.")
    intent = INTENT_MODEL.predict([text])[0]
    # Entity/word cue ensures a clearly stated operation is respected even if
    # the small demo classifier has a low-confidence phrasing.
    operation = next((op for op in operation_mentions if op in {"trend", "compare", "maximum", "minimum"}),
                     operation_mentions[0] if operation_mentions else intent)
    if len(detected_locations) > 1:
        operation = "compare"
    if re.search(r"\b(?:in|near|for)\s+(?:the\s+)?[\w-]+\s+ocean\b", text, re.I) and not detected_locations:
        raise ValueError("That ocean region isn't in the sample dataset. Try Pacific, Atlantic, Indian, Arctic, or Southern Ocean.")
    place_cue = re.search(r"\b(?:near|around|in)\s+(?:the\s+)?([a-z][\w-]*)", text, re.I)
    non_place_terms = {"january", "february", "march", "april", "may", "june", "july", "august",
                       "september", "october", "november", "december", "last", "past", "previous",
                       "this", "current", "year", "years", "month", "months", "day", "days",
                       "global", "worldwide", "all", "ocean", "sea", "region", "regions"}
    if place_cue and not detected_locations and place_cue.group(1).lower() not in non_place_terms:
        raise ValueError(f"I don't recognize '{place_cue.group(1)}' as a supported region. Name a supported country or ocean region.")
    if operation not in {"average", "maximum", "minimum", "trend", "compare"}:
        operation = "average"
    start, end = entities["start_date"], entities["end_date"]
    country_regions = [loc for loc in detected_locations if loc in {"India", "Australia", "Japan", "Indonesia", "China", "Brazil", "New Zealand"}]
    query_intent = "regional_comparison" if len(country_regions) > 1 else intent
    return OceanQuery(text=text.strip(), intent=query_intent, parameter=entities["parameters"][0], operation=operation,
                      locations=detected_locations or None, start_date=start, end_date=end,
                      region_bboxes={loc: REGION_BBOXES[loc] for loc in detected_locations} or None).validate()
