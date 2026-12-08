# SMS Shield — SMS Spam Detection with NLP and Machine Learning

University of Lahore | Artificial Intelligence semester project | Group: **12** — Abdul Hadi Shahram (70146513), Muhammad Zaid (70146398), Nadir Ali (70148756)

Local educational classifier of English SMS as ham or spam, based on the real student-provided SMS Spam Collection CSV. The browser app classifies a single message or a UTF-8 CSV, and displays the actual evaluation. It does not automatically block or delete messages.

## Run (Windows / VS Code)

Install Python 3.11–3.13 (tested on Python 3.11 and 3.13) and open the extracted project directory in VS Code. In Terminal / PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tests/check_http.py
.\.venv\Scripts\python.exe app.py
```

If `py` is unavailable, use `python` for the first command. macOS/Linux: `python3 -m venv .venv`, then use `.venv/bin/python` instead of the Windows executable above. Training regenerates the model, figures, and evaluation files; no internet is needed after dependencies are installed. The ZIP also includes a trained model; retraining is recommended for reproducibility and environment compatibility. Never load an untrusted joblib file.

Open **http://127.0.0.1:8000** in your browser. Use the two example buttons, enter your own nonsensitive text, or upload `sample_batch.csv`. Empty/invalid messages are rejected. Stop with Ctrl+C. If port 8000 is occupied, run `app.py --port 8001` and open that port. The browser must be on the same computer.

## Dataset and reproducibility

See `data/README.md` for the source, attribution and licensing caveat. `data/spam.csv` is the exact 5,572-row CSV supplied by the student. Its SHA-256 is recorded in `results/metrics.json`. Restore this file before running if cloning from GitHub. Do not substitute a differently formatted copy without adapting the loader.

- CSV encoding: Latin-1; labels `v1`, message `v2`; rejoin nonempty overflow fields using commas (best-effort recovery of 50 rows).
- Normalize Unicode, whitespace and case for duplicate checks, remove conflicting labels if any, and keep one row per normalized text. 415 duplicates removed; 5,157 rows remain (4,515 ham, 642 spam).
- Stratified 80/20 split, random seed 42: 4,125 train, 1,032 test. No normalized-text duplicates cross the split; near-duplicates can still cross it.
- Normalize URL and long digit sequences, tokenize words, compare count vectors and TF-IDF. Preserve short words and stopwords, including negation. Test unigram/bigram and smoothing settings for Naive Bayes. Do not assume stemming or stopword removal always helps.
- Fit vectorizers and classifiers together inside scikit-learn pipelines. GridSearchCV uses three stratified training folds; compare by mean spam F1, select before held-out evaluation. Compare majority baseline and four classifier families: Multinomial Naive Bayes, logistic regression, linear SVM, random forest. Naive Bayes has two feature variants.
- Default winning pipeline: CountVectorizer (unigrams, min_df=2, max_features=20,000) + MultinomialNB(alpha=0.5). TF-IDF remains implemented and evaluated, but is not the deployed winner. Model choice is data-driven, not based on test scores.

## Measured results (default settings)

`results/metrics.json` and `results/model_comparison.csv` are generated from the supplied CSV. Accuracy 98.93%, spam precision 96.80%, recall 94.53%, F1 95.65%. Confusion matrix (rows actual, columns predicted, ham then spam): `[[900, 4], [7, 121]]`. Majority baseline: 87.60% accuracy but zero spam recall and F1. 11 errors total. These are retrospective results from one split, not a promise of current real-world performance.

`results/errors.csv` records misclassified logical CSV record numbers (header counted as record 1), actual/predicted labels and lengths, not raw SMS text. Review those records locally; examples include short ordinary messages flagged as spam and conversational/promotional spam missed. Do not republish raw messages. Charts include class distribution, length distribution, model comparison, confusion matrix, ROC and precision-recall.

## Code map

| File | What to understand |
|---|---|
| `spam_core.py` | Unicode/URL/number normalization; validation, model loading and prediction |
| `train.py` | CSV cleanup, deduplication, split, feature extraction, CV, model selection, metrics, charts |
| `app.py` | Local HTTP routes, JSON validation and CSV parsing |
| `web/index.html` | Interface, fetch calls, dynamic metrics, batch results |
| `tests/test_project.py` | Dataset, preprocessing, model and invalid-input unit tests |
| `tests/check_http.py` | HTTP integration smoke test |
| `results/` | Measured evaluation, charts, error records and trained model |

## Limitations, privacy and safe use (engineering notes; not report text)

- False positives: 4 legitimate test messages would be flagged; manual review instead of deletion.
- False negatives: 7 spam messages passed; never treat ham as a security guarantee.
- Historical English corpus; modern phishing, Urdu/Roman Urdu, multilingual or obfuscated text may not be representative. Demographic fairness is not measured; dataset has no demographic fields.
- Exact normalized duplicates removed; near-duplicate templates can remain. No external/time-based validation. Model scores are not calibrated probabilities of actual fraud. For deployment, collect consented, representative recent data and validate by source/time.
- Some CSV fields are damaged; joining fragments is an approximation. URL normalization can hide meaningful domains; the model cannot verify sender identity or a URL destination.
- Local process only: no history, external calls, storage of pasted SMS, or automatic blocking. Avoid sensitive personal text. No authentication/TLS: do not expose the development server to a public network.
- Threats: adversarial spellings, evasion and misuse for surveillance. Use only on authorized messages; no scraping or covert monitoring.

## Testing evidence

Eight unit tests passed in the development environment. HTTP integration checks verified HTML, metrics, both predictions, batch prediction, invalid input/CSV, six chart endpoints, and denial of the raw-data URL. The execution environment blocks browser automation navigation to localhost, so the students must verify the visual UI and download behavior on their own computer. Run the supplied tests after any edits. See `STUDENT_HANDOFF.md` for the manual demo and checklist.

## Group 12 members and contributions

| Member | SAP ID | Role | Main files |
|---|---|---|---|
| Abdul Hadi Shahram | 70146513 | Group lead; dataset, cleaning and preprocessing; GitHub; video | `data/`, `spam_core.py`, `train.py` (read_dataset), README |
| Muhammad Zaid | 70146398 | Feature extraction, model training, evaluation and charts | `train.py` (candidates, vectorizer, main), `results/` |
| Nadir Ali | 70148756 | Web application, tests and packaging | `app.py`, `web/index.html`, `tests/`, `requirements.txt` |

## Academic integrity / AI coding assistance disclosure

ChatGPT (OpenAI) assisted in generating and revising the Python, HTML/CSS/JavaScript, tests, documentation, analysis scripts and draft viva slides. It executed the training and reported actual generated metrics. Group members must independently inspect, understand, reproduce, modify where appropriate and test the work, disclose this assistance, and identify their own genuine contributions and commit history. Do not claim AI-generated code or draft slides as entirely self-authored. The semester report must be written entirely by students without AI writing or rewriting; no report text is supplied. Verify slide-use rules with the instructors; the slides are editable study/demo aids.

## References / tools

- Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
- Almeida, T.A., Gomez Hidalgo, J.M., & Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering: New Collection and Results. ACM DocEng '11. Dataset-associated research paper.
- Kaggle export (likely source of supplied file): https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
- Python: https://docs.python.org/3/ (http.server, csv, json, unittest, re, unicodedata)
- scikit-learn: https://scikit-learn.org/stable/ (pipelines, text feature extraction, CV, classifiers, metrics)
- pandas: https://pandas.pydata.org/docs/ (CSV loading and tabular processing)
- NumPy: https://numpy.org/doc/ (arrays)
- Matplotlib: https://matplotlib.org/stable/ (evaluation plots)
- Joblib: https://joblib.readthedocs.io/ (model persistence)
- PptxGenJS: https://gitbrent.github.io/PptxGenJS/ (editable draft slides)
- OpenAI ChatGPT: AI coding assistance, as disclosed above.

The group must add any sources/tutorials actually used during its own work.
