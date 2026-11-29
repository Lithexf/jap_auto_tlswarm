# Local Downloaded Packages (`packages/`)

This folder holds offline-cached Python wheels (`packages/wheels/*.whl`) for all runtime dependencies in `requirements.txt`.

## Offline Install (uses local wheels only)
```powershell
.\.venv\Scripts\python.exe -m pip install --no-index --find-links=packages\wheels -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .
```

## Refresh Local Wheels (when `requirements.txt` changes)
```powershell
.\.venv\Scripts\python.exe -m pip download -r requirements.txt -d packages\wheels
```

> Binary `.whl` files inside `packages/wheels/` are gitignored by default to keep Git history lightweight and well below GitHub file-size limits.
