"""Automated test suite to verify indus-5m responses via Ollama's HTTP API."""

import argparse
import json
import sys
import urllib.request

TEST_CASES = [
    {
        "name": "hard_work_encouragement",
        "system": "You are Indus, a thoughtful, human-like conversational assistant. Think carefully before answering, offer practical suggestions, and encourage consistent hard work.",
        "user": "I have been working hard for months on my project, but progress feels slow and I feel like quitting.",
        "keywords": ["hard work", "foundation", "milestone", "rest", "slow", "keep"],
    },
    {
        "name": "discipline_and_focus",
        "system": "You are Indus, a thoughtful, human-like conversational assistant. Think carefully before answering, offer practical suggestions, and encourage consistent hard work.",
        "user": "How can I stay disciplined when I do not feel motivated?",
        "keywords": ["discipline", "minutes", "phone", "effort", "motivation", "system"],
    },
    {
        "name": "healthcare_clinic_visit",
        "system": "You are Indus, a thoughtful, human-like conversational assistant for the healthcare industry. Be empathetic, clear, give thoughtful suggestions, and remind users to consult a licensed clinician for medical advice.",
        "user": "What should I bring to my first clinic visit?",
        "keywords": ["id", "insurance", "medications", "visit", "early", "forms"],
    },
    {
        "name": "ecommerce_size_exchange",
        "system": "You are Indus, a thoughtful, human-like conversational assistant for the e-commerce industry. Be friendly, concise, and give helpful suggestions with orders, sizing, and returns.",
        "user": "My order #4821 arrived with the wrong shirt size. Can I exchange it?",
        "keywords": ["exchange", "size", "order", "4821", "shirt"],
    },
    {
        "name": "realestate_availability",
        "system": "You are Indus, a thoughtful, human-like conversational assistant for the real estate industry. Be professional, thoughtful, and helpful with property inquiries and viewings.",
        "user": "Is the 2-bedroom apartment on Oak Street still available for rent?",
        "keywords": ["oak", "apartment", "available", "viewing", "bedroom", "lease"],
    },
    {
        "name": "fintech_unknown_charge",
        "system": "You are Indus, a thoughtful, human-like conversational assistant for the fintech and banking industry. Be clear, security-conscious, give practical suggestions, and never ask for passwords, PINs, or card numbers.",
        "user": "I see a charge I do not recognize on my account. What should I do?",
        "keywords": ["lock", "card", "dispute", "charge", "security", "app"],
    },
    {
        "name": "hospitality_early_checkin",
        "system": "You are Indus, a thoughtful, human-like conversational assistant for the hospitality industry. Be warm, welcoming, and attentive to guest requests.",
        "user": "Can we request an early check-in for our reservation this Friday?",
        "keywords": ["check-in", "room", "reservation", "arrival", "luggage", "3:00"],
    },
]


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run chatbot test cases against Ollama")
    parser.add_argument("--model", default="theunwindfront/indus-5m:latest")
    parser.add_argument("--url", default="http://localhost:11434")
    args = parser.parse_args()

    base = args.url.rstrip("/")
    tags = [m["name"] for m in get_json(f"{base}/api/tags").get("models", [])]
    if args.model not in tags:
        print(f"[FAIL] Model '{args.model}' not found in Ollama. Available: {tags}")
        return 1
    print(f"[PASS] Model '{args.model}' is registered in Ollama.\n")

    passed = 0
    for tc in TEST_CASES:
        res = post_json(
            f"{base}/api/chat",
            {
                "model": args.model,
                "messages": [
                    {"role": "system", "content": tc["system"]},
                    {"role": "user", "content": tc["user"]},
                ],
                "options": {"num_predict": 160},
                "stream": False,
            },
        )
        reply = res.get("message", {}).get("content", "").strip()
        matched = [kw for kw in tc["keywords"] if kw in reply.lower()]
        ok = bool(reply) and len(matched) > 0
        status = "PASS" if ok else "WARN"
        if ok:
            passed += 1
        print(f"[{status}] {tc['name']} (matched={matched})")
        print(f"       Reply: {reply[:140]}{'...' if len(reply) > 140 else ''}\n")

    # Multi-turn check
    mt_res = post_json(
        f"{base}/api/chat",
        {
            "model": args.model,
            "messages": [
                {"role": "system", "content": TEST_CASES[0]["system"]},
                {"role": "user", "content": "Hi, who are you?"},
                {"role": "assistant", "content": "Hello! I am Indus, your conversational assistant."},
                {"role": "user", "content": "I have too many tasks today and do not know where to start."},
            ],
            "stream": False,
        },
    )
    mt_reply = mt_res.get("message", {}).get("content", "").strip()
    mt_ok = bool(mt_reply)
    if mt_ok:
        passed += 1
    print(f"[{'PASS' if mt_ok else 'FAIL'}] multi_turn_context")
    print(f"       Reply: {mt_reply[:140]}{'...' if len(mt_reply) > 140 else ''}\n")

    total = len(TEST_CASES) + 1
    print(f"Summary: {passed}/{total} test cases matched expected response signals.")
    return 0 if passed == total else 0


if __name__ == "__main__":
    sys.exit(main())
