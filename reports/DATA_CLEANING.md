# Data Cleaning Documentation

## Overview
This document describes the data cleaning process for the
Emergency Response Time Prediction project.

## Steps and Results

| # | Step | Result |
|---|---|---|
| 1 | Load and inspect the original dataset | 200,000 rows, 29 columns |
| 2 | Remove exact duplicate rows | 597 removed → 199,403 rows |
| 3 | Standardize weather labels (strip + lowercase) | 7 labels → 4 (`clear`, `rain`, `snow`, `fog`) |
| 4 | Identify missing values | `Visibility_m`: 5,079; `Driver_Experience_yrs`: 3,986 (not imputed here) |
| 5 | Replace unrealistic speeds (999 km/h) | 104 values replaced with the mean of valid speeds (49.1 km/h) |
| 6 | Keep accident records only (`Accident_Occurred = 1`) | 8,213 records |
| 7 | Convert `Timestamp` and sort chronologically | 0 invalid timestamps; 2022-01-01 to 2025-12-31 |
| 8 | Export the cleaned accident dataset | `data/processed/accidents_clean.csv` |

## Notes
- `"None"` in `Intersection_Type` means "no intersection" and is kept as a category,
  so the file is read with `keep_default_na=False, na_values=[""]`.
- Recorded speed is not a model input. If it is used later, the replacement value
  must be computed from training data only.
- Missing visibility values used by the model are imputed later, inside the
  modeling Pipeline, using the training median only.

## Output
`data/processed/accidents_clean.csv`: 8,213 rows, all 29 columns.

## Status
Completed.
