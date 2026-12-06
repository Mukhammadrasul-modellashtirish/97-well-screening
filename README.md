# 97-well-screening

Rule-based validation of archival borehole passports and pump–well compatibility screening.

Code accompanying the paper *"Rule-Based Validation and Pump–Well Compatibility Screening of Archival
Borehole Passports for Rural Groundwater Supply"* (ICAIIT 2026, submitted).

## What it does

1. **Parsing** – reads a semicolon-separated passport table and decodes submersible pump designations
   `ETsV d-Q-H` into nominal flow `Qn` (l/s) and head `Hn` (m).
2. **Record linkage** – groups repeated passports of one borehole by the hydraulic signature
   (static level, dynamic level, discharge, drawdown, screen top and bottom); lists near-duplicates and
   pump conflicts for manual review.
3. **Consistency rules R1–R5** – specific capacity identity (with detection of reciprocal `s/Q` entries),
   level balance, screen length, dynamic level vs screen bottom, cementation vs screen top.
4. **Pump–well rules R6–R9** – submergence, pump setting vs screen, nominal flow vs yield, head reserve.
5. **Comparison** with Tukey fences, z-score, modified z-score (MAD) and robust Mahalanobis distance.

## Usage

```
pip install -r requirements.txt
python src/passport_check.py passports.csv out
python src/figures.py out
```

Input columns (one row per passport, `;` separated):
`id; name; hs; hd; Q; s; qs_reported; qs_calc; screen_top; screen_bottom; screen_len; T; k; pump; pump_depth; cement_depth; note`
(levels and depths in m below ground, Q in l/s, specific capacity in l/s/m). Derived columns are ignored and recomputed.

Thresholds (`TOL_QS`, `MIN_SUBM`, `H_DELIVERY`, ...) are set at the top of `passport_check.py`.

## Data

The passports used in the paper belong to a water utility and are **not** included in this repository.

## License

MIT
