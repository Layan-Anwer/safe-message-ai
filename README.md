# layan/SafeMessage AI

Educational prototype for English SMS spam classification. Starter scaffold created with AI assistance; not a deployed or completed student project until the steps below are actually performed.

## Method
Public UCI SMS Spam Collection; remove conflicting labels and normalized duplicates before stratified 80/20 split (seed 42). Train TF-IDF + Multinomial Naive Bayes on training data only; compare with the most-frequent-label baseline. Report accuracy, spam precision, spam recall, spam F1 and confusion matrix on held-out data.

## Reproduce
Open SafeMessage_AI.ipynb in Google Colab and run cells in order. Upload actual results.json, confusion_matrix.png and the executed notebook after verifying them.
For the web demo, deploy app.py via Streamlit Community Cloud. The app uses model.py and requirements.txt; it trains a model using the same workflow.

## Actual evaluation
Pending until the notebook is run. Replace this section with measured results and actual errors observed. Do not copy illustrative numbers.

## Student contribution and development log
Pending. Record actual dates, decisions, tests, errors fixed and changes personally made. Credit AI assistance. Add the real deployment link only after it works.

## Limitations
English-only educational experiment. Spam is not equivalent to fraud, and an ordinary classification does not establish safety. The demonstration does not intentionally store submitted text; hosting providers process requests. Use fictional examples only; do not enter private messages, credentials or sensitive information.

## Data attribution
Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
Dataset license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The workflow filters and deduplicates messages before splitting.
