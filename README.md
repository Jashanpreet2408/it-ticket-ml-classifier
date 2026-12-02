# IT Service Desk ML Ticket Classifier

![CI](https://github.com/Jashanpreet2408/it-ticket-ml-classifier/actions/workflows/ci.yml/badge.svg)

Modular Python NLP & Machine Learning prototype accompanying my BCA Major Project (*"Impact of AI-Driven Automation on IT Service Desk Efficiency"*). Automates IT service desk triage through text sanitization, supervised ticket categorization, Tier-1 self-service deflection, and load-aware technician routing.

## Architecture

`Raw Ticket` -> `TicketIngester` -> `AITicketClassifier (TF-IDF + LinearSVC)` -> `ChatbotDeflectionEngine` / `IntelligentRouter`

### Core Components

* **TicketIngester:** Strips HTML tags and punctuation while preserving alphanumeric error codes (`502`, `504`, `443`) and normalizing whitespace.
* **AITicketClassifier:** `scikit-learn` pipeline combining `TfidfVectorizer(ngram_range=(1, 2), stop_words="english")` with `LinearSVC(class_weight="balanced")`. Selected over heavier neural baselines for deterministic training, low latency, and strong generalization on sparse IT ticket text.
* **ChatbotDeflectionEngine:** Keyword-signature matcher that auto-deflects routine Tier-1 requests (password resets, VPN access, standard software licenses).
* **IntelligentRouter:** Deterministic scoring engine balancing technician skill match (`+100`) against active queue load (`-10` per open ticket).

## Reproducible Evaluation

To keep the repository self-contained without exposing proprietary enterprise tickets, `classifier.py` ships with a balanced 100-ticket synthetic dataset (20 samples across 5 IT support categories) evaluated with 5-fold stratified cross-validation in CI:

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
├── .github/workflows/ci.yml   # Automated pytest & 5-fold CV run on Python 3.11/3.12
├── tests/test_classifier.py   # Unit, routing, deflection & CV baseline tests
├── classifier.py              # Core ML pipeline, CLI, deflection & routing engine
├── pytest.ini
├── requirements.txt
└── README.md
~~~
