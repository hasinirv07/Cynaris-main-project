# Testing Documentation

Run from the project root:

```
python -m pytest tests -q
```

## Suites

| File | Covers | Dependencies |
| --- | --- | --- |
| `tests/test_data_cleaner.py` | duplicate/missing-text removal, cleaning application, input immutability, short-review filtering | pandas |
| `tests/test_preprocessor.py` | URL/HTML/@mention/emoji removal, contraction expansion, whitespace collapse, Devanagari and Hinglish preservation, lowercase option | none |
| `tests/test_data_loader.py` | rating-to-label mapping, label derivation when sentiment is missing/invalid, fatal column errors, validation report fields | pandas |
| `tests/test_dataset_splitter.py` | split sizes vs configured fractions, stratification, determinism, impossible-fraction and tiny-class errors | pandas |
| `tests/test_evaluation.py` | accuracy/macro-F1/weighted-F1/per-class correctness, majority-class failure detection | none |
| `tests/test_baseline_model.py` | baseline fit/predict, probability normalisation, joblib save/load roundtrip | scikit-learn (skips without) |
| `tests/test_tokenizer.py` | tokenizer shapes, truncation at max_length, ReviewDataset items and label ids, missing-column rejection | transformers (skips without) |
| `tests/test_api.py` | /health backend reporting, /predict payload and validation errors, batch counts, /model/info, /history, /analytics structure | fastapi + httpx (skips without); starts the real app lifecycle |
| `tests/test_database.py` | repository add/list-recent/delete and analytics aggregation on an isolated temp SQLite database | sqlalchemy (skips without) |

Dependency-guarded suites use `pytest.importorskip`, so the suite stays green on machines without
the optional heavy stacks while exercising them fully where they are installed.

## Verified runs in this project history

- After Milestone 1: 28 tests passing (data suites).
- After Milestone 2 code: 43 tests passing (adds metrics, baseline and tokenizer suites).
- The API and database suites were authored during Milestones 3–4 completion but have NOT been
  executed yet in this workspace because the local shell stopped running commands; run the pytest
  command above to execute them.
