# 97-well-screening

Rule-based validation of archival borehole passports and pump–well compatibility screening.

Code accompanying the paper *"Rule-Based Validation and Pump–Well Compatibility Screening of Archival Borehole
Passports for Rural Groundwater Supply"* (ICAIIT 2026, Vol. 15(2), paper 62, revised version).

## What it does

1. **Parsing** – reads a semicolon-separated passport table, decodes `ETsV d-Q-H` pump designations into nominal
   flow `Qn = Q/3.6` (l/s) and head `Hn` (m); rule **R0** flags missing, zero or negative inputs.
2. **Borehole identity** – boreholes are identified by well number and coordinates (from a separate id table);
   the test-data signature (hs, Q, s, screen) is used only to detect **copied test data (R10)**.
3. **Consistency rules** – **R1** specific capacity q_rep = Q/s within ±τ (two-sided, with reciprocal-entry
   classification), **R4** dynamic level above screen bottom, **R5** cementation above screen top.
4. **Pump–well screening** – **R6** submergence, **R7** pump above screen, **R8** Qn ≤ yield, **R9** head reserve Hn − hd ≥ H_del (H_del = 28.24 m, tank-inlet height measured at a typical elevated tank; pipe friction neglected).
   These are screening flags based on nominal pump data, not proof of malfunction.
5. **Evaluation** – controlled error injection (300 replicates) with Tukey fences, two-sided z-score, modified
   z-score, FastMCD Mahalanobis and a learned-constraint regression as baselines; threshold sensitivity;
   linkage validation against well numbers and coordinates.

## Files

| File | Purpose |
|---|---|
| `src/passport_check.py` | Rules R0–R10, borehole-level statistics, pump–well screening |
| `src/evaluate_v2.py` | Error injection, baselines (incl. FastMCD), sensitivity table |
| `src/linkage_check.py` | Precision/recall of signature linkage against well number + coordinates |
| `src/make_synthetic.py` | Generator of the synthetic replica (needs the real table; not runnable without it) |
| `src/figures.py` | Figures |
| `data/synthetic_passports.csv`, `data/synthetic_ids.csv` | Synthetic replica: same format, distributions and error types as the archive; no real record |

## Usage

```
pip install -r requirements.txt
python src/passport_check.py data/synthetic_passports.csv out data/synthetic_ids.csv
python src/evaluate_v2.py data/synthetic_passports.csv out
python src/linkage_check.py out/records_flags.csv data/synthetic_ids.csv out/linkage_check.json
python src/figures.py out
```

## Data

The real passports belong to a water utility and are not published. The synthetic replica reproduces their
structure and error types so that the code can be run and tested end to end.

## License

MIT
