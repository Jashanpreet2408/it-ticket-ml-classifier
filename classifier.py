"""
AI-Driven IT Service Desk Automation Prototype
Implements TF-IDF + LinearSVC ticket classification, skill/load-based
IntelligentRouter, and Tier-1 ChatbotDeflectionEngine.
"""

import re
from typing import Dict, List, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

TRAINING_DATA = [
    ("Production web server down 502 bad gateway timeout", "Network and Connectivity"),
    ("VPN tunnel dropped packet loss on core router", "Network and Connectivity"),
    ("DNS resolution failure across branch office subnets", "Network and Connectivity"),
    ("User account locked out Active Directory password reset", "Account and Access Management"),
    ("Outlook MFA token expired unable to login", "Account and Access Management"),
    ("Forgot password cannot access employee portal", "Account and Access Management"),
    ("Need Microsoft Visio and Adobe Acrobat license", "Software and Licensing"),
    ("MS Project installation failing license key invalid", "Software and Licensing"),
    ("Laptop battery swelling and docking station not detected", "Hardware and Peripheral Support"),
    ("Monitor display flickering external keyboard unresponsive", "Hardware and Peripheral Support"),
    ("PostgreSQL database connection pool exhausted", "Application and Database Errors"),
    ("High replication lag on primary RDS instance ERP timeout", "Application and Database Errors"),
]


class TicketIngester:
    @staticmethod
    def clean_text(raw_text: str) -> str:
        clean = re.sub(r"<.*?>", "", raw_text)
        clean = re.sub(r"[^a-zA-Z\s]", " ", clean)
        return re.sub(r"\s+", " ", clean.lower().strip())


class AITicketClassifier:
    def __init__(self) -> None:
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
            ("clf", LinearSVC(random_state=42, class_weight="balanced")),
        ])

    def train(self, texts: List[str], labels: List[str]) -> None:
        cleaned = [TicketIngester.clean_text(t) for t in texts]
        self.pipeline.fit(cleaned, labels)

    def predict(self, ticket_text: str) -> str:
        return self.pipeline.predict([TicketIngester.clean_text(ticket_text)])[0]


class ChatbotDeflectionEngine:
    def __init__(self) -> None:
        self.deflection_signatures = {
            "password_reset": ["reset password", "forgot password", "locked out"],
            "vpn_access": ["vpn setup", "cisco anyconnect", "cannot connect"],
            "software_license": ["need visio", "adobe acrobat", "ms project"],
        }

    def analyze_intent(self, user_text: str) -> Optional[str]:
        lowered = user_text.lower()
        for intent, keywords in self.deflection_signatures.items():
            if any(kw in lowered for kw in keywords):
                return intent
        return None


class IntelligentRouter:
    def __init__(self, technicians: List[Dict]) -> None:
        self.technicians = technicians

    def assign_ticket(self, predicted_category: str) -> str:
        best_tech_id, highest_score = None, -9999
        for tech in self.technicians:
            score = (100 if predicted_category in tech["skills"] else 0) - (tech["current_load"] * 10)
            if score > highest_score:
                highest_score, best_tech_id = score, tech["tech_id"]
        for tech in self.technicians:
            if tech["tech_id"] == best_tech_id:
                tech["current_load"] += 1
                break
        return best_tech_id


def main() -> None:
    texts, labels = zip(*TRAINING_DATA)
    classifier = AITicketClassifier()
    classifier.train(list(texts), list(labels))

    chatbot = ChatbotDeflectionEngine()
    router = IntelligentRouter([
        {"tech_id": "TECH-01", "skills": ["Network and Connectivity"], "current_load": 2},
        {"tech_id": "TECH-02", "skills": ["Application and Database Errors"], "current_load": 1},
        {"tech_id": "TECH-03", "skills": ["Account and Access Management"], "current_load": 3},
    ])

    sample_tickets = [
        "Hi, I am locked out of my account and need a password reset urgently",
        "Multiple users experiencing HTTP 502 timeout and VPN packet loss",
        "Primary RDS database queries timing out due to connection pool exhaustion",
    ]

    for ticket in sample_tickets:
        category = classifier.predict(ticket)
        intent = chatbot.analyze_intent(ticket)
        if intent:
            print(f"Ticket: {ticket}\n -> Category: {category} | Action: Auto-Deflected ({intent})\n")
        else:
            assignee = router.assign_ticket(category)
            print(f"Ticket: {ticket}\n -> Category: {category} | Routed to: {assignee}\n")


if __name__ == "__main__":
    main()
