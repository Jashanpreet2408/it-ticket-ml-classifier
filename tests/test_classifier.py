import pytest

from classifier import (
    TRAINING_DATA,
    AITicketClassifier,
    ChatbotDeflectionEngine,
    IntelligentRouter,
    TicketIngester,
)


def test_clean_text_strips_html_and_keeps_error_codes():
    raw = "<b>ERROR</b> HTTP 502:   Gateway Timeout!!!"
    assert TicketIngester.clean_text(raw) == "error http 502 gateway timeout"


@pytest.mark.parametrize("ticket,expected", [
    ("Production server down HTTP 502 packet loss", "Network and Connectivity"),
    ("User locked out needs Active Directory password reset", "Account and Access Management"),
    ("Requesting Microsoft Visio and Adobe Acrobat license", "Software and Licensing"),
    ("Laptop battery swelling and monitor flickering", "Hardware and Peripheral Support"),
    ("PostgreSQL connection pool exhausted on RDS instance", "Application and Database Errors"),
])
def test_classifier_predicts_all_categories(ticket, expected):
    texts, labels = zip(*TRAINING_DATA)
    clf = AITicketClassifier()
    clf.train(list(texts), list(labels))
    assert clf.predict(ticket) == expected


def test_cross_validation_meets_baseline():
    texts, labels = zip(*TRAINING_DATA)
    clf = AITicketClassifier()
    metrics = clf.evaluate(list(texts), list(labels), cv=5)
    assert metrics["samples"] == 100
    assert metrics["accuracy"] >= 0.80
    assert metrics["macro_f1"] >= 0.80


def test_deflection_engine_intents():
    bot = ChatbotDeflectionEngine()
    assert bot.analyze_intent("Need Microsoft Visio installed") == "software_license"
    assert bot.analyze_intent("Account locked out forgot password") == "password_reset"
    assert bot.analyze_intent("PostgreSQL deadlock on primary RDS") is None


def test_router_prioritizes_skill_and_balances_load():
    router = IntelligentRouter([
        {"tech_id": "T1", "skills": ["Network and Connectivity"], "current_load": 2},
        {"tech_id": "T2", "skills": ["Network and Connectivity"], "current_load": 1},
        {"tech_id": "T3", "skills": ["Software and Licensing"], "current_load": 0},
    ])
    assert router.assign_ticket("Network and Connectivity") == "T2"
    assert router.technicians[1]["current_load"] == 2
    assert router.assign_ticket("Software and Licensing") == "T3"


def test_router_handles_empty_roster():
    router = IntelligentRouter([])
    assert router.assign_ticket("Network and Connectivity") == "UNASSIGNED"
