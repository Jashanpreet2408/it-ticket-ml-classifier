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

# Balanced synthetic IT service desk dataset (20 samples per category, 100 total)
TRAINING_DATA: List[Tuple[str, str]] = [
    # Network and Connectivity (20)
    ("Production web server down with 502 bad gateway network timeout", "Network and Connectivity"),
    ("VPN tunnel dropped causing packet loss on core router", "Network and Connectivity"),
    ("DNS resolution failure across branch office network subnets", "Network and Connectivity"),
    ("Corporate WiFi network disconnecting repeatedly on floor three", "Network and Connectivity"),
    ("Firewall blocking outbound HTTPS port 443 network traffic", "Network and Connectivity"),
    ("High network latency and ping packet loss on London WAN link", "Network and Connectivity"),
    ("Cisco AnyConnect VPN client stuck connecting to corporate gateway", "Network and Connectivity"),
    ("Ethernet switch port has no network link in conference room", "Network and Connectivity"),
    ("Load balancer gateway health check failing with HTTP 504 timeout", "Network and Connectivity"),
    ("DHCP server scope exhausted unable to assign network IP address", "Network and Connectivity"),
    ("Remote employee VPN connection timing out every ten minutes", "Network and Connectivity"),
    ("Internal DNS server not resolving intranet domain names", "Network and Connectivity"),
    ("Core network switch interface flapping causing intermittent packet loss", "Network and Connectivity"),
    ("Firewall rule change needed for partner VPN gateway access", "Network and Connectivity"),
    ("Branch office WAN router offline and network unreachable", "Network and Connectivity"),
    ("Guest WiFi portal failing to issue IP address via DHCP", "Network and Connectivity"),
    ("Slow network bandwidth and high latency accessing cloud gateway", "Network and Connectivity"),
    ("VPN split tunnel routing failing for internal subnet addresses", "Network and Connectivity"),
    ("HTTP 502 gateway error on edge reverse proxy network node", "Network and Connectivity"),
    ("Ethernet cable connected but workstation shows no network gateway", "Network and Connectivity"),
    # Account and Access Management (20)
    ("User account locked out needs Active Directory password reset", "Account and Access Management"),
    ("Outlook MFA token expired user unable to login to account", "Account and Access Management"),
    ("Forgot password cannot login to employee self service portal", "Account and Access Management"),
    ("New hire needs SSO account provisioning and Okta group access", "Account and Access Management"),
    ("Permission denied accessing finance SharePoint folder for user account", "Account and Access Management"),
    ("Service account password expired causing login authentication failure", "Account and Access Management"),
    ("Requesting admin access elevation for Azure cloud user account", "Account and Access Management"),
    ("Two factor MFA authenticator app reset needed after phone change", "Account and Access Management"),
    ("Offboarding request disable Active Directory user account and login", "Account and Access Management"),
    ("Unable to unlock Windows account after forced password reset", "Account and Access Management"),
    ("SSO login loop blocking user access to HR portal", "Account and Access Management"),
    ("Locked out of Active Directory account after failed password attempts", "Account and Access Management"),
    ("Need read write folder permission added to marketing user account", "Account and Access Management"),
    ("MFA push notification not arriving during corporate account login", "Account and Access Management"),
    ("Reset expired temporary password for contractor Active Directory account", "Account and Access Management"),
    ("User needs elevated admin access granted on staging jump server", "Account and Access Management"),
    ("Revoke shared mailbox access permission for departed team user", "Account and Access Management"),
    ("Invalid credentials error after changing corporate SSO login password", "Account and Access Management"),
    ("Account unlock requested for remote user unable to login", "Account and Access Management"),
    ("Provision Okta MFA token and standard domain access for intern", "Account and Access Management"),
    # Software and Licensing (20)
    ("Need Microsoft Visio and Adobe Acrobat software license", "Software and Licensing"),
    ("MS Project software installation failing with invalid license key", "Software and Licensing"),
    ("Requesting JetBrains PyCharm enterprise software license renewal", "Software and Licensing"),
    ("Office 365 Excel software crashing on startup after update", "Software and Licensing"),
    ("Zoom desktop app stuck during mandatory software upgrade", "Software and Licensing"),
    ("AutoCAD license server unreachable software activation expired", "Software and Licensing"),
    ("Install Python and VS Code via company software center", "Software and Licensing"),
    ("Slack desktop software not syncing messages after latest patch", "Software and Licensing"),
    ("Adobe Creative Cloud subscription license seat assignment needed", "Software and Licensing"),
    ("Power BI Pro software license request for analytics reporting", "Software and Licensing"),
    ("Renew expiring Adobe Acrobat Pro license for legal team", "Software and Licensing"),
    ("Office 365 Outlook desktop app needs repair after software patch", "Software and Licensing"),
    ("Unable to install Microsoft Visio package from software center", "Software and Licensing"),
    ("Software license activation failed after Windows upgrade", "Software and Licensing"),
    ("Requesting new Tableau desktop license and software installation", "Software and Licensing"),
    ("Microsoft Teams desktop app freezing following weekly software update", "Software and Licensing"),
    ("Need Visual Studio enterprise subscription license assigned", "Software and Licensing"),
    ("Software center installation stuck at downloading Office update", "Software and Licensing"),
    ("Expired software license warning popping up in Adobe Illustrator", "Software and Licensing"),
    ("Approve standard software upgrade and install latest Chrome patch", "Software and Licensing"),
    # Hardware and Peripheral Support (20)
    ("Laptop battery swelling and docking station not detected", "Hardware and Peripheral Support"),
    ("Monitor display flickering and external keyboard unresponsive", "Hardware and Peripheral Support"),
    ("Laptop overheating with loud hardware fan noise during boot", "Hardware and Peripheral Support"),
    ("USB-C charger port loose laptop battery not charging reliably", "Hardware and Peripheral Support"),
    ("Office printer hardware paper jam and toner cartridge empty", "Hardware and Peripheral Support"),
    ("Bluetooth headset microphone not working with laptop audio", "Hardware and Peripheral Support"),
    ("Cracked laptop screen replacement requested for hardware damage", "Hardware and Peripheral Support"),
    ("External webcam not detected on laptop USB docking port", "Hardware and Peripheral Support"),
    ("Wireless mouse and keyboard freezing despite fresh battery", "Hardware and Peripheral Support"),
    ("Dual monitor HDMI display blank through workstation docking station", "Hardware and Peripheral Support"),
    ("Replacement laptop charger adapter needed for office desk", "Hardware and Peripheral Support"),
    ("External monitor power LED blinking with black display screen", "Hardware and Peripheral Support"),
    ("Laptop keyboard keys sticking and trackpad hardware unresponsive", "Hardware and Peripheral Support"),
    ("USB docking station randomly disconnecting monitor and mouse", "Hardware and Peripheral Support"),
    ("Conference room printer showing hardware fuser error code", "Hardware and Peripheral Support"),
    ("Laptop battery draining rapidly within one hour off charger", "Hardware and Peripheral Support"),
    ("Wired headset audio cutting out on laptop USB port", "Hardware and Peripheral Support"),
    ("Need spare ergonomic keyboard and wireless mouse peripheral", "Hardware and Peripheral Support"),
    ("Laptop screen hinge cracked hardware repair required", "Hardware and Peripheral Support"),
    ("Docking station failing to charge laptop and detect external display", "Hardware and Peripheral Support"),
    # Application and Database Errors (20)
    ("PostgreSQL database connection pool exhausted in production", "Application and Database Errors"),
    ("High replication lag on primary RDS database causing ERP timeout", "Application and Database Errors"),
    ("Unhandled HTTP 500 internal server error on billing microservice API", "Application and Database Errors"),
    ("SQL Server database deadlock aborting nightly ETL batch job", "Application and Database Errors"),
    ("SAP ERP application throwing null pointer exception on order save", "Application and Database Errors"),
    ("Redis cache eviction spike causing slow backend API query responses", "Application and Database Errors"),
    ("Oracle database tablespace full preventing SQL transaction commits", "Application and Database Errors"),
    ("Java heap out of memory crash on inventory microservice application", "Application and Database Errors"),
    ("Kafka consumer lag growing on payment processing backend application", "Application and Database Errors"),
    ("CRM web application returning HTTP 503 service unavailable error", "Application and Database Errors"),
    ("Slow SQL query locking orders table in production PostgreSQL database", "Application and Database Errors"),
    ("Billing API microservice crashing with HTTP 500 unhandled exception", "Application and Database Errors"),
    ("Primary RDS database failover triggered application connection timeout", "Application and Database Errors"),
    ("ERP invoice generation job failing with SQL syntax exception", "Application and Database Errors"),
    ("Backend application memory leak causing frequent pod crash restarts", "Application and Database Errors"),
    ("Redis cache connection timeout breaking checkout API requests", "Application and Database Errors"),
    ("PostgreSQL database backup job failed with disk full error", "Application and Database Errors"),
    ("Internal CRM application throwing 500 server error on report export", "Application and Database Errors"),
    ("Database deadlock detected during concurrent inventory SQL update", "Application and Database Errors"),
    ("Payment microservice API returning 503 error after schema migration", "Application and Database Errors"),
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
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_features=5000)),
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
