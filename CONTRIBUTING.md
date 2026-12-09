# Contributing to OceanLens

Thanks for your interest in improving OceanLens. The project is an educational scientific-data demonstration; changes should keep data provenance explicit and preserve the distinction between scientific and synthetic data.

## Before opening a change

1. Check existing issues or discuss substantial changes before investing in a large implementation.
2. Keep changes focused and avoid committing credentials, local caches, generated archives, or data whose redistribution terms have not been checked.
3. For scientific data behavior, document the product, version, source URL, variable, units, temporal/spatial resolution, and missing-data behavior. Do not silently substitute synthetic values for a failed real-data request.
4. For NLP changes, add or update labeled examples and tests without using the same examples for both training and evaluation.

## Development setup

```bash
git clone <repository-url>
cd OceanLens
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the app with `streamlit run app.py` and the test suite with `pytest -q`.

## Tests and review

- Add focused tests for behavior you change. Use mocked HTTP responses or small temporary NetCDF fixtures so tests do not require live scientific-data services.
- Run `pytest -q` before submitting and include the actual result in the pull request description.
- Manually inspect the query interpretation and provenance display when modifying the UI or source routing.
- Do not claim a live retrieval is verified based only on mocked tests.

## Pull requests

Use a concise title and describe the motivation, implementation, and any scientific/data implications. Include test commands and results, note changed product assumptions or coverage, and attach screenshots only when they help review a visible UI change. Keep generated data files out of the pull request unless their source, license/terms, size, and purpose have been reviewed explicitly.

## Code of conduct

Be respectful, constructive, and clear in project discussions. Report disagreements about data quality or interpretation with reproducible evidence and source references.
