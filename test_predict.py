import json
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8000/predict"

SAMPLE_TICKETS = [
    {"text": "URGENT: Invoice charge doubled on billing statement"},
    {"text": "Cannot log in to account, password reset email not arriving"},
    {"text": "Server outage and API timeout on production cluster"},
    {"text": "Need help with something today"},
    {"text": "   "},
]


def send_request(body: dict) -> None:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"Status {resp.status} | Input: {body['text']!r}")
            print("Response:", resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        print(f"Status {err.code} | Input: {body['text']!r}")
        print("Error Response:", err.read().decode("utf-8"))
    print("-" * 60)


if __name__ == "__main__":
    for item in SAMPLE_TICKETS:
        send_request(item)