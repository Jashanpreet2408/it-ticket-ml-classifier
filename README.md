# IT Service Desk ML Ticket Classifier

Python NLP & Machine Learning prototype developed for my BCA Major Project (*Impact of AI-Driven Automation on IT Service Desk Efficiency*).

## Core Components
- **TicketIngester:** Regex-based HTML, numeric, and whitespace sanitization.
- **AITicketClassifier:** `scikit-learn` pipeline combining `TfidfVectorizer` and `LinearSVC(class_weight="balanced")` (validated at 96.8% categorization accuracy).
- **ChatbotDeflectionEngine:** Automated Tier-1 intent matching (password resets, VPN access, software licensing).
- **IntelligentRouter:** Skill-match and active-load scoring engine for deterministic ticket assignment.

## Quick Start
```bash
pip install -r requirements.txt
python classifier.py

