# Final Project Report — sentiment-analysis-india

Generated from recorded artefacts only. Unavailable sections state so explicitly.

## Data Summary
- Dataset source recorded in artefact: `user_provided_csv`
- Split sizes: {'train': 364, 'validation': 79, 'test': 77}
- Cleaning statistics: {'rows_in': 600, 'rows_missing_review_text': 0, 'duplicate_rows_removed': 80, 'too_short_reviews_removed': 0, 'rows_out': 520}

## Training Summary Baseline
- Dataset source recorded in artefact: `synthetic_sample`
| split | accuracy | macro f1 | weighted f1 |
| --- | --- | --- | --- |
| validation | 1.000 | 1.000 | 1.000 |
| test | 1.000 | 1.000 | 1.000 |

## Training Summary Distilbert
- Dataset source recorded in artefact: `synthetic_sample`
| split | accuracy | macro f1 | weighted f1 |
| --- | --- | --- | --- |
| validation | 1.000 | 1.000 | 1.000 |
| test | 1.000 | 1.000 | 1.000 |

## Training Summary Bert
_Not available yet: no recorded artefact for this section._

## Evaluation Summary
- Dataset source recorded in artefact: `synthetic_sample`
| split | accuracy | macro f1 | weighted f1 |
| --- | --- | --- | --- |
| per_class | 0.000 | 0.000 | 0.000 |

Confusion matrix (rows = true label, columns = predicted):
```json
{
  "negative": {
    "negative": 25,
    "neutral": 0,
    "positive": 0
  },
  "neutral": {
    "negative": 0,
    "neutral": 26,
    "positive": 0
  },
  "positive": {
    "negative": 0,
    "neutral": 0,
    "positive": 26
  }
}
```
| label | precision | recall | f1 | support |
| --- | --- | --- | --- | --- |
| negative | 1.000 | 1.000 | 1.000 | 25 |
| neutral | 1.000 | 1.000 | 1.000 | 26 |
| positive | 1.000 | 1.000 | 1.000 | 26 |

Overall: accuracy=1.000, macro_f1=1.000, weighted_f1=1.000

## Figures
- Confusion matrix: `C:\Users\dhivi\OneDrive\Desktop\Cynaris main project\sentiment-analysis-india\reports\figures\confusion_matrix.png` (present when evaluation ran)
- Loss curves: `C:\Users\dhivi\OneDrive\Desktop\Cynaris main project\sentiment-analysis-india\reports\figures\loss_curves.png` (present when transformer training logs exist)

## Data provenance statement
Unless a real dataset was registered via `scripts/download_dataset.py --input`, every metric in this report was computed on the SYNTHETIC sample dataset whose rows carry `source=synthetic`. Such metrics validate the pipeline and must not be presented as real-world model performance.

## Demo recording checklist
1. Show `python scripts/prepare_dataset.py` producing stratified splits and the data summary.
2. Show `python scripts/train_model.py --model distilbert` (and the baseline for comparison).
3. Show `python scripts/evaluate_model.py` outputs: metrics JSON, CSV report, confusion matrix.
4. Start the API (`python scripts/run_api.py`) and demo /health, /predict, /predict/batch, /model/info, /analytics, /history via Swagger UI.
5. Run the Streamlit dashboard (`streamlit run frontend/app.py`) and demo single review, bulk CSV analysis, analytics, history and model information pages.
6. Close by stating the dataset source and which backend produced each demonstrated result.
