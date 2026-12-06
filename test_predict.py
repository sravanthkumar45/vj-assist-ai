import json
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8000/predict"

SAMPLE_TICKETS = [
    {"text": "URGENT: Production billing API returning 500 error on checkout"},
    {"text": "Password reset link expired and user cannot log in"},
    {"text": "VPN tunnel drops every 15 minutes on office Wi-Fi"},
    {"text": "Need license upgrade quote for 25 new support agents"},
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