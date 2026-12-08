import json
import urllib.error
import urllib.request

BASE_URL = "http://127.0.0.1:8000"

SAMPLE_TICKETS = [
    {"text": "URGENT: Invoice charge doubled on monthly billing statement"},
    {"text": "Cannot log in to account, password reset email not arriving"},
    {"text": "Server outage and API timeout on production cluster"},
    {"text": "Please add export to CSV button on ticket report"},
    {"text": "Need help with something"},
]

FEEDBACK_ITEMS = [
    {
        "ticket_text": "VPN tunnel drops every 15 minutes on office Wi-Fi",
        "predicted_label": "network",
        "confidence": 0.42,
        "corrected_label": "infrastructure",
        "reviewer_notes": "Routed to infra team",
    },
    {
        "ticket_text": "Need help with something",
        "predicted_label": "general",
        "confidence": 0.28,
        "corrected_label": None,
        "reviewer_notes": "Vague ticket flagged for manual triage",
    },
    {
        "ticket_text": "Password reset link expired on user portal",
        "predicted_label": "access",
        "confidence": 0.51,
        "corrected_label": "access",
        "reviewer_notes": "Prediction was accurate",
    },
]


def call_api(method: str, path: str, payload: dict | None = None) -> None:
    url = f"{BASE_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"{method} {path} -> Status {resp.status}")
            print(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        print(f"{method} {path} -> Status {err.code}")
        print(err.read().decode("utf-8"))
    print("-" * 60)


if __name__ == "__main__":
    print("=== Testing POST /predict (5 sample tickets) ===")
    for item in SAMPLE_TICKETS:
        call_api("POST", "/predict", item)

    print("=== Testing POST /feedback (3 feedback entries) ===")
    for fb in FEEDBACK_ITEMS:
        call_api("POST", "/feedback", fb)

    print("=== Testing GET /analysis/summary ===")
    call_api("GET", "/analysis/summary")