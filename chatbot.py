"""
Day 01 - Basic AI Chatbot (CLI)

Features:
  1. Chat with conversation history (the model remembers earlier messages)
  2. /summarize  -> text summarization using a prompt-engineered system prompt
  3. /json       -> structured JSON response (validated + parsed)
  4. Error handling -> retries, rate limits, network errors, bad JSON
"""

import json
import os
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import anthropic
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("MODEL", "claude-sonnet-4-5")
PROVIDER = os.getenv("PROVIDER", "anthropic").lower()
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
DEMO_MODE = "--demo" in sys.argv
MAX_HISTORY_MESSAGES = 20  # keep only the latest messages so requests stay small
MAX_RETRIES = 3

client = (
    anthropic.Anthropic()
    if PROVIDER == "anthropic" and os.getenv("ANTHROPIC_API_KEY")
    else None
)

# ---------------------------------------------------------------------------
# Prompts (prompt engineering: role + rules + output format)
# ---------------------------------------------------------------------------

CHAT_SYSTEM = (
    "You are a friendly and helpful AI assistant. "
    "Answer clearly and keep replies short unless the user asks for detail. "
    "If you are not sure about something, say so instead of guessing."
)

SUMMARY_SYSTEM = (
    "You are an expert summarizer. Summarize the text the user gives you.\n"
    "Rules:\n"
    "- Use only information that is in the text. Do not add new facts.\n"
    "- Write 3 short bullet points, then one line starting with 'TL;DR:'.\n"
    "- Keep the original meaning and tone."
)

JSON_SYSTEM = (
    "You are an API that analyses text. Reply with ONLY a valid JSON object. "
    "No explanation, no markdown, no code fences.\n"
    "The JSON must have exactly these keys:\n"
    '  "summary": string (max 2 sentences),\n'
    '  "key_points": list of exactly 3 strings,\n'
    '  "sentiment": one of "positive", "neutral", "negative",\n'
    '  "topics": list of short strings.'
)

JSON_REQUIRED_KEYS = {"summary", "key_points", "sentiment", "topics"}


def demo_response(messages, system):
    """Return clearly-labeled deterministic responses for a no-API walkthrough."""
    text = messages[-1]["content"]

    if system == CHAT_SYSTEM:
        if "what is my name" in text.lower():
            for message in reversed(messages[:-1]):
                match = re.search(r"\bmy name is ([A-Za-z][A-Za-z'-]*)", message["content"], re.I)
                if match:
                    return f"Your name is {match.group(1)}."
        match = re.search(r"\bmy name is ([A-Za-z][A-Za-z'-]*)", text, re.I)
        if match:
            return f"Nice to meet you, {match.group(1)}! I'll remember that in this demo."
        return f"Demo response: I received your message: {text}"

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
    if system == SUMMARY_SYSTEM:
        points = (sentences + [text] * 3)[:3]
        return "\n".join(f"- {point}" for point in points) + f"\nTL;DR: {sentences[0] if sentences else text}"

    if system == JSON_SYSTEM:
        positive_words = {"good", "great", "excellent", "love", "helpful", "clear"}
        negative_words = {"bad", "poor", "hate", "awful", "broken"}
        words = re.findall(r"\b[a-zA-Z][a-zA-Z'-]*\b", text)
        lowered = {word.lower() for word in words}
        sentiment = "neutral"
        if lowered & positive_words:
            sentiment = "positive"
        if lowered & negative_words:
            sentiment = "negative"
        key_points = (sentences + [text] * 3)[:3]
        topics = list(dict.fromkeys(word.lower() for word in words if len(word) > 4))[:4]
        return json.dumps(
            {
                "summary": sentences[0] if sentences else text,
                "key_points": key_points,
                "sentiment": sentiment,
                "topics": topics,
            }
        )

    return "Demo response unavailable for this request."


# ---------------------------------------------------------------------------
# Core LLM call with error handling
# ---------------------------------------------------------------------------

def call_ollama(messages, system, max_tokens):
    """Send a non-streaming chat request to the local Ollama server."""
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "messages": [{"role": "system", "content": system}, *messages],
        "options": {"num_predict": max_tokens},
    }
    request = Request(
        f"{OLLAMA_HOST}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            print("[error] Ollama returned an unexpected response.")
            return None
        return content
    except HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace").strip()
        print(f"[error] Ollama returned HTTP {e.code}: {detail or e.reason}")
        return None
    except URLError as e:
        print(f"[error] Cannot reach Ollama at {OLLAMA_HOST}. Is Ollama running? ({e.reason})")
        return None
    except (TimeoutError, json.JSONDecodeError) as e:
        print(f"[error] Ollama request failed: {e}")
        return None


def call_llm(messages, system, max_tokens=1000):
    """Send messages to the model. Returns text, or None if it failed."""
    if DEMO_MODE:
        return demo_response(messages, system)

    if PROVIDER == "ollama":
        return call_ollama(messages, system, max_tokens)
    if PROVIDER != "anthropic":
        print(f"[error] Unsupported provider: {PROVIDER}. Use 'anthropic' or 'ollama'.")
        return None

    if client is None:
        print("[error] ANTHROPIC_API_KEY not found. Copy env.example to .env and add your key.")
        return None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
            )
            return "".join(b.text for b in response.content if b.type == "text")

        except anthropic.AuthenticationError:
            print("[error] Invalid API key. Check your .env file.")
            return None

        except (anthropic.RateLimitError, anthropic.APIConnectionError) as e:
            # Temporary problems: wait and try again (1s, 2s, 4s ...)
            wait = 2 ** (attempt - 1)
            print(f"[warn] {type(e).__name__}. Retry {attempt}/{MAX_RETRIES} in {wait}s...")
            time.sleep(wait)

        except anthropic.APIStatusError as e:
            if e.status_code >= 500:  # server side problem, worth retrying
                wait = 2 ** (attempt - 1)
                print(f"[warn] Server error {e.status_code}. Retry {attempt}/{MAX_RETRIES} in {wait}s...")
                time.sleep(wait)
            else:  # 4xx = our request is wrong, retrying will not help
                print(f"[error] API returned {e.status_code}: {e.message}")
                return None

        except anthropic.APIError as e:
            print(f"[error] Anthropic API error: {e}")
            return None

    print("[error] Failed after several retries. Please try again later.")
    return None


# ---------------------------------------------------------------------------
# Feature 1: chat with history
# ---------------------------------------------------------------------------


def trim_history(history):
    """Keep the last N messages. The list must start with a 'user' message."""
    trimmed = history[-MAX_HISTORY_MESSAGES:]
    while trimmed and trimmed[0]["role"] != "user":
        trimmed = trimmed[1:]
    return trimmed


def chat(history, user_text):
    history.append({"role": "user", "content": user_text})
    reply = call_llm(trim_history(history), CHAT_SYSTEM)
    if reply is None:
        history.pop()  # remove the failed message so history stays valid
        return None
    history.append({"role": "assistant", "content": reply})
    return reply


# ---------------------------------------------------------------------------
# Feature 2: summarization
# ---------------------------------------------------------------------------


def summarize(text):
    return call_llm([{"role": "user", "content": text}], SUMMARY_SYSTEM)


# ---------------------------------------------------------------------------
# Feature 3: structured JSON output
# ---------------------------------------------------------------------------


def extract_json(raw):
    """Parse JSON even if the model wrapped it in ``` fences or added extra text."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in the response")
    return json.loads(raw[start : end + 1])


def structured_analysis(text, attempts=2):
    for attempt in range(1, attempts + 1):
        raw = call_llm([{"role": "user", "content": text}], JSON_SYSTEM)
        if raw is None:
            return None
        try:
            data = extract_json(raw)
            if not isinstance(data, dict):
                raise ValueError("Response must be a JSON object")
            missing = JSON_REQUIRED_KEYS - data.keys()
            if missing:
                raise ValueError(f"Missing keys: {missing}")
            if (
                not isinstance(data["summary"], str)
                or not isinstance(data["key_points"], list)
                or len(data["key_points"]) != 3
                or not all(isinstance(point, str) for point in data["key_points"])
                or not isinstance(data["sentiment"], str)
                or data["sentiment"] not in {"positive", "neutral", "negative"}
                or not isinstance(data["topics"], list)
                or not all(isinstance(topic, str) for topic in data["topics"])
            ):
                raise ValueError("JSON fields do not match the required types or values")
            if set(data) != JSON_REQUIRED_KEYS:
                raise ValueError("JSON contains unexpected keys")
            return data
        except (ValueError, json.JSONDecodeError) as e:
            print(f"[warn] Bad JSON (attempt {attempt}/{attempts}): {e}")
    print("[error] Could not get valid JSON from the model.")
    return None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

HELP = """
Commands:
  /summarize <text>   Summarize the text
  /json <text>        Get structured JSON analysis of the text
  /history            Show conversation history
  /reset              Clear conversation history
  /help               Show this help
  /quit               Exit
Anything else is sent to the chatbot.
"""


def main():
    if PROVIDER not in {"anthropic", "ollama"} and not DEMO_MODE:
        sys.exit(f"Unsupported provider: {PROVIDER}. Use 'anthropic' or 'ollama'.")
    if PROVIDER == "anthropic" and client is None and not DEMO_MODE:
        sys.exit("ANTHROPIC_API_KEY not found. Copy env.example to .env and add your key.")

    history = []
    if DEMO_MODE:
        print("Offline demo mode (responses are simulated; no API calls). Type /help for commands.")
    elif PROVIDER == "ollama":
        print(f"AI Chatbot ready (local Ollama model: {OLLAMA_MODEL}). Type /help for commands.")
    else:
        print(f"AI Chatbot ready (model: {MODEL}). Type /help for commands.")

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        if user_input == "/quit":
            print("Bye!")
            break
        elif user_input == "/help":
            print(HELP)
        elif user_input == "/reset":
            history.clear()
            print("History cleared.")
        elif user_input == "/history":
            if not history:
                print("(empty)")
            for m in history:
                print(f"{m['role']}: {m['content'][:100]}")
        elif user_input.startswith("/summarize "):
            result = summarize(user_input[len("/summarize "):])
            if result:
                print(f"\nSummary:\n{result}")
        elif user_input.startswith("/json "):
            data = structured_analysis(user_input[len("/json "):])
            if data:
                print("\n" + json.dumps(data, indent=2, ensure_ascii=False))
        else:
            reply = chat(history, user_input)
            if reply:
                print(f"\nBot: {reply}")


if __name__ == "__main__":
    main()
