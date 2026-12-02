# IT Service Desk ML Ticket Classifier

![CI](https://github.com/Jashanpreet2408/it-ticket-ml-classifier/actions/workflows/ci.yml/badge.svg)

Modular Python NLP & Machine Learning prototype accompanying my BCA Major Project (*"Impact of AI-Driven Automation on IT Service Desk Efficiency"*). Automates IT service desk triage through text sanitization, supervised ticket categorization, Tier-1 self-service deflection, and load-aware technician routing.

## Architecture

`Raw Ticket` -> `TicketIngester` -> `AITicketClassifier (TF-IDF + LinearSVC)` -> `ChatbotDeflectionEngine` / `IntelligentRouter`

### Core Components

* **TicketIngester:** Strips HTML tags and punctuation while preserving alphanumeric error codes (`502`, `504`, `443`) and normalizing whitespace.
* **AITicketClassifier:** `scikit-learn` pipeline combining `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")` with `LinearSVC(class_weight="balanced")`. Selected over heavier neural baselines for deterministic training, low latency, and strong generalization on sparse IT ticket text.
* **ChatbotDeflectionEngine:** Keyword-signature matcher that auto-deflects routine Tier-1 requests (password resets, VPN access, standard software licenses).
* **IntelligentRouter:** Deterministic scoring engine balancing technician skill match (`+100`) against active queue load (`-10` per open ticket).

## Evaluation Results (5-Fold Stratified CV)

Evaluated automatically in CI on a balanced 75-ticket synthetic dataset (`dataset.py`, 15 samples per class) so proprietary enterprise tickets stay private while results remain 100% reproducible:

* **Overall Accuracy:** `97.33%`
* **Macro F1-Score:** `0.9733`

| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Account and Access Management | 1.00 | 1.00 | 1.00 | 15 |
| Application and Database Errors | 0.94 | 1.00 | 0.97 | 15 |
| Hardware and Peripheral Support | 1.00 | 0.93 | 0.97 | 15 |
| Network and Connectivity | 0.93 | 0.93 | 0.93 | 15 |
| Software and Licensing | 1.00 | 1.00 | 1.00 | 15 |

Reproduce locally:

~~~bash
python classifier.py --evaluate
~~~

## Quick Start

~~~bash
pip install -r requirements.txt
python classifier.py
~~~

Classify and route a custom ticket from the CLI:

~~~bash
python classifier.py --ticket "PostgreSQL database timeout on production ERP"
~~~

Run automated unit tests:

~~~bash
pip install pytest
pytest -v
~~~

## Project Structure

~~~text
it-ticket-ml-classifier/
├── .github/workflows/ci.yml   # Automated pytest & 5-fold CV on Python 3.11/3.12
├── tests/test_classifier.py   # Unit, routing, deflection & CV baseline tests
├── classifier.py              # Core ML pipeline, CLI, deflection & routing engine
├── dataset.py                 # Balanced 75-ticket synthetic IT support dataset
├── pytest.ini
├── requirements.txt
└── README.md
~~~
