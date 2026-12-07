# Day 01 - Basic AI Chatbot

A command-line chatbot built with the Anthropic API (Python).

## Requirements
- Python 3.10 or newer
- An Anthropic API key

## Features
- Chat with **conversation history** (last 20 messages are sent each time)
- `/summarize <text>` - text summarization with a prompt-engineered system prompt
- `/json <text>` - **structured JSON** output (summary, key_points, sentiment, topics), parsed and validated
- **Error handling** - retries with exponential backoff for rate limits, network and server errors; clear messages for bad API key; JSON repair/retry
- `/history`, `/reset`, `/help`, `/quit`

## Setup
```bash
python -m venv venv
```

On Windows PowerShell, activate the environment and install dependencies:
```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item env.example .env
```
Open `.env`, add your `ANTHROPIC_API_KEY`, then start the chatbot:
```powershell
python chatbot.py
```

On macOS/Linux, activate with `source venv/bin/activate` and copy the config with
`cp env.example .env`. The model can be changed through the `MODEL` setting in
`.env`.

## Example
```
You: My name is Ali and I am learning RAG.
Bot: Nice to meet you, Ali! ...
You: What is my name?
Bot: Your name is Ali.            <- history works

You: /json The new phone has a great camera but the battery is poor.
{
  "summary": "...",
  "key_points": ["...", "...", "..."],
  "sentiment": "neutral",
  "topics": ["phone", "camera", "battery"]
}
```

## How it works
1. `call_llm()` - one function that talks to the API and handles all errors.
2. `chat()` - appends each message to a `history` list; the whole list is sent every time because the API itself is stateless.
3. `summarize()` - same API call but with a summarizer system prompt (role + rules + format).
4. `structured_analysis()` - system prompt requests JSON only; `extract_json()` strips code fences; fields, types and allowed values are validated; one retry on invalid output.

## What I learned

**LLM (Large Language Model):** A model trained on huge amounts of text that predicts the next token. It understands and writes language, but it only knows what was in its training data and has no memory between API calls.

**Generative AI:** AI that creates new content (text, images, code, audio) instead of only classifying or predicting. LLMs are one type of GenAI.

**Agentic AI:** An LLM that does not only answer, but plans, uses tools (search, email, code, APIs) and takes multiple steps toward a goal with little human help. Needs guardrails because it can take real actions.

**RAG (Retrieval-Augmented Generation):** Before answering, the system searches your own documents (usually in a vector database), adds the relevant chunks to the prompt, and the LLM answers from them. This reduces hallucination and lets the model use private or fresh data without retraining.

**n8n:** A low-code workflow automation tool. You connect nodes (triggers, APIs, AI/LLM nodes, databases) visually to automate tasks, e.g. "new email -> LLM summarizes -> send to Slack".

**OpenClaw:** An open-source personal AI agent that runs on your own machine and connects an LLM (Claude, GPT or a local model) to messaging apps and tools, with persistent memory and skills. It shows what agentic AI looks like in practice, but it needs broad permissions, so security and careful setup matter.

**Prompt engineering:** Clear role, clear rules, and an exact output format give much better results. For JSON, say "only JSON", list the keys, and still validate the output in code.

**Challenges:** model sometimes wraps JSON in markdown fences (fixed with `extract_json`); failed requests must not stay in history (fixed with `pop()`); rate limits need retries with backoff.
