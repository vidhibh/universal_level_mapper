# Universal Job Title -> Level Predictor

Predicts enterprise title level (`L0` to `L9`) from raw job titles using semantic embeddings plus rule-based calibration.

## Overview
- Works for many job families, not only engineering.
- Uses alias-aware semantic matching against a curated title hierarchy.
- Outputs:
  - Predicted level (`L0`-`L9`)
  - Family (`IC`, `Manager`, `Executive`)
  - Confidence and raw similarity
  - Explainable reasoning and boundary guidance
- Open-source stack: `streamlit`, `sentence-transformers`, `scikit-learn`, `numpy`.

## Model Used
- It uses the sentence embedding model `all-MiniLM-L6-v2` via `sentence-transformers` in `models/predictor.py`.

## Project Structure
- `app.py`: Streamlit UI and prediction display.
- `models/predictor.py`: core prediction pipeline (embedding, similarity, score adjustment, explanation).
- `hierarchy/reference.py`: level-aligned title alias library (`L0`-`L9`).
- `hierarchy/leveling_standard.py`: family rubric, function/region variants, and level boundary text.
- `monitoring/prediction_logger.py`: CSV logging for every prediction (`logs/prediction_log.csv`).
- `scripts/evaluate_titles.py`: batch evaluation on labeled CSVs.
- `scripts/build_holdout_review.py`: creates review candidates from low-confidence/unseen logged titles.
- `scripts/merge_review_into_holdout.py`: merges labeled review rows into holdout dataset.

## How Prediction Works
1. Normalize input title text (expand known shorthand/acronyms).
2. Encode title into embedding vector using `all-MiniLM-L6-v2`.
3. Compute cosine similarity against embeddings of reference titles.
4. Apply rule-based score calibration:
   - track consistency (`IC` vs `Manager` vs `Executive`)
   - seniority cues (`junior`, `senior`, `staff`, `principal`, `director`, `vp`, etc.)
   - exact/near-exact phrase boosts
   - penalties to reduce cross-track mismatches
5. Select best candidate, map to level/family, compute confidence, and generate explanation text.

## Quick Start (Windows)
```powershell
cd d:\downloads\Title_level_predic\title_level_predictor

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run UI:
```powershell
streamlit run app.py
```

Quick single-title check:
```powershell
python -c "from models.predictor import predict; print(predict('senior prompt engineer'))"
```

## Evaluation
Evaluate sample dataset:
```powershell
python scripts/evaluate_titles.py --input test_titles.csv
```

Write misclassified rows:
```powershell
python scripts/evaluate_titles.py --input test_titles.csv --write-misclassified misclassified.csv
```

Evaluate holdout:
```powershell
python scripts/evaluate_titles.py --input test_titles_holdout.csv --write-misclassified holdout_misclassified.csv
```

## Continuous Improvement Loop
1. Run app; predictions are logged to `logs/prediction_log.csv`.
2. Build review file from low-confidence/new titles:
```powershell
python scripts/build_holdout_review.py --log logs/prediction_log.csv --out test_titles_holdout_review.csv
```
3. Manually fill `expected_level` in `test_titles_holdout_review.csv`.
4. Merge reviewed rows into holdout:
```powershell
python scripts/merge_review_into_holdout.py --review test_titles_holdout_review.csv --holdout test_titles_holdout.csv
```
5. Re-run holdout evaluation:
```powershell
python scripts/evaluate_titles.py --input test_titles_holdout.csv --write-misclassified holdout_misclassified.csv
```

## Script Details
### `scripts/evaluate_titles.py`
- Input: labeled CSV with `title, expected_level`.
- Output: accuracy summary, per-level breakdown, misclassification list.
- Optional output file: misclassified rows CSV.

### `scripts/build_holdout_review.py`
- Input: prediction log + existing test/holdout files.
- Output: `test_titles_holdout_review.csv` containing flagged titles needing human labels.
- Flags titles by low confidence and unseen/novel behavior.

### `scripts/merge_review_into_holdout.py`
- Input: labeled review file + holdout file.
- Output: updated `test_titles_holdout.csv`.
- Validates expected levels (`L0`-`L9`) and deduplicates by title.

## Example Inputs
- Principal Machine Learning Engineer
- Staff Software Engineer
- Head of AI
- Senior Data Scientist

## Generated Artifacts
These files are created when related commands run:
- `logs/prediction_log.csv`
- `misclassified.csv`
- `holdout_misclassified.csv`
- `test_titles_holdout_review.csv`
