# customai

[![CI](https://github.com/zips/customai/actions/workflows/ci.yml/badge.svg)](https://github.com/zips/customai/actions/workflows/ci.yml)

Make your own AI assistant: give it a name, instructions and a folder of your documents, and chat with it in your browser or terminal. It answers from your documents and tells you which ones it used.

It runs on any model with an OpenAI-compatible chat API. Use a hosted one (OpenAI, OpenRouter, Groq, Together) or keep everything on your own computer with a local model through Ollama, LM Studio or a llama.cpp server. Your settings and documents stay in a folder you own. Python, no dependencies.

```console
$ customai new support-bot --name "Acme Helper"
created support-bot/assistant.json
$ cp ~/company-docs/*.md support-bot/knowledge/
$ customai serve support-bot --open
Acme Helper is running at http://127.0.0.1:8000/ (Ctrl-C to stop)
```

## Install

```bash
pip install git+https://github.com/zips/customai
```

Then pick a model. The default settings use a local model through [Ollama](https://ollama.com):

```bash
ollama pull llama3.2
ollama serve
```

## Make an assistant

`customai new <folder>` creates this:

```
support-bot/
  assistant.json
  knowledge/
    about.md
```

Edit `assistant.json`:

```json
{
  "name": "Acme Helper",
  "description": "Answers questions about Acme Cloud",
  "instructions": "You are Acme Helper. Answer customers' questions about Acme Cloud in plain language. Keep answers short. If the documents do not cover a question, say so and suggest contacting support@acme.example.",
  "model": "llama3.2",
  "base_url": "http://localhost:11434/v1",
  "api_key_env": "",
  "temperature": 0.3,
  "knowledge": ["knowledge"],
  "starters": ["How do I reset my password?", "When am I billed?"],
  "top_k": 4
}
```

| Setting | Meaning |
| --- | --- |
| `name`, `description` | Shown at the top of the chat page |
| `instructions` | The system prompt: who the assistant is and how it should answer |
| `model` | The model name your server knows, such as `llama3.2` or `gpt-4o-mini` |
| `base_url` | The server's OpenAI-compatible address, ending in `/v1` |
| `api_key_env` | The name of the environment variable that holds the API key. The key itself never goes in the file |
| `temperature` | 0 for steady answers, higher for more variety |
| `knowledge` | Files or folders of documents, relative to the assistant folder |
| `starters` | Example questions shown as buttons |
| `top_k` | How many passages from your documents to include with each question (0 turns it off) |

To use a hosted model instead, for example OpenAI:

```json
"model": "gpt-4o-mini",
"base_url": "https://api.openai.com/v1",
"api_key_env": "OPENAI_API_KEY"
```

```bash
export OPENAI_API_KEY=sk-...
```

## Use it

```bash
customai serve support-bot          # chat page at http://127.0.0.1:8000
customai chat support-bot           # chat in the terminal
customai ask "When am I billed?" --path support-bot          # one answer, for scripts
customai ask "When am I billed?" --path support-bot --json   # {"answer": ..., "sources": [...]}
customai check support-bot --ping   # check the settings, list documents, test the model
```

## How it uses your documents

Documents (Markdown, text, HTML, CSV, JSON, YAML) are split into passages of about 1,200 characters along paragraph breaks. For each question, the passages that match it best (BM25, the ranking search engines use) go into the system prompt with their file names, and the assistant is told to name its sources and to say when the documents do not cover a question. The chat page lists the documents used under each answer.

This keyword search needs no embedding model and works offline. It finds passages that share words with the question; a question worded very differently from your documents may miss them.

## Safety

- The server listens on `127.0.0.1`, your own computer, unless you pass `--host`. If you share it on a network, anyone who reaches it can use your API key.
- The chat page refuses requests from other websites, and only accepts user and assistant messages: a visitor cannot replace your instructions.
- Answers are shown as text, never run as HTML.
- API keys come from environment variables; a settings file containing a key is refused.

## Limits

- One assistant per server, and conversations are not saved: refreshing the page starts over.
- Documents are read when the assistant starts. Restart it after you change them.
- No PDF or Word files yet: convert them to text first.
- Tested here against a stand-in for an OpenAI-compatible server, not against each provider. Servers that ignore streaming and answer all at once are handled too.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

MIT licensed.
