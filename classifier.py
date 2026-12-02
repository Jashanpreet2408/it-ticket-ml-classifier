"""
AI-Driven IT Service Desk Automation Prototype.
Implements TF-IDF + LinearSVC ticket classification, 5-fold stratified
evaluation, Tier-1 ChatbotDeflectionEngine, and skill/load-based IntelligentRouter.
"""
import argparse
import re
from typing import Any, Dict, List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# Balanced synthetic IT service desk dataset (10 samples per category)
TRAINING_DATA: List[Tuple[str, str]] = [
    # Network and Connectivity
    ("Production web server down 502 bad gateway timeout", "Network and Connectivity"),
    ("VPN tunnel dropped packet loss on core router", "Network and Connectivity"),
    ("DNS resolution failure across branch office subnets", "Network and Connectivity"),
    ("Corporate WiFi disconnecting repeatedly on floor three", "Network and Connectivity"),
    ("Firewall blocking outbound HTTPS port 443 to vendor API", "Network and Connectivity"),
    ("High latency and ping spikes on London WAN link", "Network and Connectivity"),
    ("Cisco AnyConnect VPN client stuck at authenticating", "Network and Connectivity"),
    ("Ethernet wall jack has no link light in conference room", "Network and Connectivity"),
    ("Load balancer health check failing with HTTP 504 timeout", "Network and Connectivity"),
    ("DHCP scope exhausted unable to assign IP address", "Network and Connectivity"),
    # Account and Access Management
    ("User account locked out Active Directory password reset", "Account and Access Management"),
    ("Outlook MFA token expired unable to login", "Account and Access Management"),
    ("Forgot password cannot access employee portal", "Account and Access Management"),
    ("New hire needs SSO provisioning and Okta group access", "Account and Access Management"),
    ("Permission denied accessing finance SharePoint folder", "Account and Access Management"),
    ("Service account credentials expired causing auth failure", "Account and Access Management"),
    ("Requesting admin privilege elevation for Azure subscription", "Account and Access Management"),
    ("Two factor authenticator app reset after phone replacement", "Account and Access Management"),
    ("Offboarding request disable Active Directory user login", "Account and Access Management"),
    ("Unable to unlock Windows workstation after password change", "Account and Access Management"),
    # Software and Licensing
    ("Need Microsoft Visio and Adobe Acrobat license", "Software and Licensing"),
    ("MS Project installation failing license key invalid", "Software and Licensing"),
    ("Requesting JetBrains PyCharm enterprise license renewal", "Software and Licensing"),
    ("Office 365 Excel crashing on startup after update", "Software and Licensing"),
    ("Zoom desktop client stuck on mandatory software upgrade", "Software and Licensing"),
    ("AutoCAD license server unreachable activation expired", "Software and Licensing"),
    ("Install Python and VS Code via company software center", "Software and Licensing"),
    ("Slack desktop application not syncing messages after patch", "Software and Licensing"),
    ("Adobe Creative Cloud subscription seat assignment needed", "Software and Licensing"),
    ("Power BI Pro license request for analytics reporting", "Software and Licensing"),
    # Hardware and Peripheral Support
    ("Laptop battery swelling and docking station not detected", "Hardware and Peripheral Support"),
    ("Monitor display flickering external keyboard unresponsive", "Hardware and Peripheral Support"),
    ("ThinkPad overheating fan grinding loud noise during boot", "Hardware and Peripheral Support"),
    ("USB-C charger port loose laptop not charging reliably", "Hardware and Peripheral Support"),
    ("Office network printer paper jam and toner cartridge empty", "Hardware and Peripheral Support"),
    ("Bluetooth headset microphone not working on Teams calls", "Hardware and Peripheral Support"),
    ("Cracked laptop screen replacement request hardware damage", "Hardware and Peripheral Support"),
    ("Webcam not detected in device manager after reboot", "Hardware and Peripheral Support"),
    ("Wireless mouse cursor freezing despite fresh batteries", "Hardware and Peripheral Support"),
    ("Dual monitor HDMI output blank on workstation dock", "Hardware and Peripheral Support"),
    # Application and Database Errors
    ("PostgreSQL database connection pool exhausted", "Application and Database Errors"),
    ("High replication lag on primary RDS instance ERP timeout", "Application and Database Errors"),
    ("Unhandled 500 internal server error on billing microservice", "Application and Database Errors"),
    ("SQL Server deadlock aborting nightly ETL batch job", "Application and Database Errors"),
    ("SAP ERP order submission throwing null pointer exception", "Application and Database Errors"),
    ("Redis cache eviction spike causing slow API responses", "Application and Database Errors"),
    ("Oracle tablespace full preventing transaction commits", "Application and Database Errors"),
    ("Java heap out of memory crash on inventory service", "Application and Database Errors"),
    ("Kafka consumer lag growing on payment processing topic", "Application and Database Errors"),
    ("CRM web application throwing HTTP 503 service unavailable", "Application and Database Errors"),
]


class TicketIngester:
    @staticmethod
    def clean_text(raw_text: str) -> str:
        clean = re.sub(r"<.*?>", " ", raw_text)
        clean = re.sub(r"[^a-zA-Z0-9\s]", " ", clean)
        return re.sub(r"\s+", " ", clean.lower()).strip()


class AITicketClassifier:
    def __init__(self) -> None:
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)),
            ("clf", LinearSVC(random_state=42, class_weight="balanced", dual="auto")),
        ])

    def train(self, texts: List[str], labels: List[str]) -> None:
        cleaned = [TicketIngester.clean_text(t) for t in texts]
        self.pipeline.fit(cleaned, labels)

    def predict(self, ticket_text: str) -> str:
        return str(self.pipeline.predict([TicketIngester.clean_text(ticket_text)])[0])

    def evaluate(self, texts: List[str], labels: List[str], cv: int = 5) -> Dict[str, Any]:
        cleaned = [TicketIngester.clean_text(t) for t in texts]
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        preds = cross_val_predict(self.pipeline, cleaned, labels, cv=skf)
        return {
            "cv_folds": cv,
            "samples": len(texts),
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
            "report": classification_report(labels, preds, zero_division=0),
        }


class ChatbotDeflectionEngine:
    def __init__(self) -> None:
        self.deflection_signatures = {
            "password_reset": ["reset password", "forgot password", "locked out", "password reset"],
            "vpn_access": ["vpn setup", "cisco anyconnect", "vpn client", "vpn tunnel"],
            "software_license": ["visio", "adobe acrobat", "ms project", "license renewal"],
        }

    def analyze_intent(self, user_text: str) -> Optional[str]:
        lowered = TicketIngester.clean_text(user_text)
        for intent, keywords in self.deflection_signatures.items():
            if any(kw in lowered for kw in keywords):
                return intent
        return None


class IntelligentRouter:
    def __init__(self, technicians: List[Dict[str, Any]]) -> None:
        self.technicians = technicians

    def assign_ticket(self, predicted_category: str) -> str:
        if not self.technicians:
            return "UNASSIGNED"
        best_tech = max(
            self.technicians,
            key=lambda tech: (100 if predicted_category in tech["skills"] else 0) - (tech["current_load"] * 10),
        )
        best_tech["current_load"] += 1
        return str(best_tech["tech_id"])


def build_default_router() -> IntelligentRouter:
    return IntelligentRouter([
        {"tech_id": "TECH-01", "skills": ["Network and Connectivity"], "current_load": 2},
        {"tech_id": "TECH-02", "skills": ["Application and Database Errors"], "current_load": 1},
        {"tech_id": "TECH-03", "skills": ["Account and Access Management"], "current_load": 3},
        {"tech_id": "TECH-04", "skills": ["Hardware and Peripheral Support", "Software and Licensing"], "current_load": 1},
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="IT Service Desk ML Ticket Classifier & Router")
    parser.add_argument("--evaluate", action="store_true", help="Run 5-fold stratified cross-validation")
    parser.add_argument("--ticket", type=str, help="Classify and route a single ticket string")
    args = parser.parse_args()

    texts, labels = zip(*TRAINING_DATA)
    classifier = AITicketClassifier()

    if args.evaluate:
        metrics = classifier.evaluate(list(texts), list(labels), cv=5)
        print(f"5-Fold Stratified CV ({metrics['samples']} synthetic tickets)")
        print(f"Accuracy: {metrics['accuracy']:.2%} | Macro F1: {metrics['macro_f1']:.4f}\n")
        print(metrics["report"])
        return

    classifier.train(list(texts), list(labels))
    chatbot = ChatbotDeflectionEngine()
    router = build_default_router()

    tickets = [args.ticket] if args.ticket else [
        "Hi, I am locked out of my account and need a password reset urgently.",
        "Multiple users experiencing HTTP 502 timeout and VPN packet loss.",
        "Primary RDS database queries timing out due to connection pool exhaustion.",
    ]

    for ticket in tickets:
        category = classifier.predict(ticket)
        intent = chatbot.analyze_intent(ticket)
        if intent:
            print(f"Ticket: {ticket}\n -> Category: {category} | Action: Auto-Deflected ({intent})\n")
        else:
            assignee = router.assign_ticket(category)
            print(f"Ticket: {ticket}\n -> Category: {category} | Routed to: {assignee}\n")


if __name__ == "__main__":
    main()
