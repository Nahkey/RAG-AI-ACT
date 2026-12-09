# AI Act RAG assistant for Hansken

Ask questions about the AI Act requirements for high-risk AI systems (Articles 8–15) and get
an answer that is based only on the article texts, with precise citations such as `(Art. 14(4)(d))`.

It is meant to help the Hansken team assess new features against the AI Act. It supports the
assessment; it does not replace legal advice.

It uses two models on the internal vLLM servers at `vllm-hansken.holmes.nl`:

| Role | Model | Server |
|---|---|---|
| Search (embeddings) | `google/embeddinggemma-300m` | port 8000 |
| Writing the answer (LLM) | `Qwen/Qwen4-35B-A3B-FP8` | port 8003 |

---

## Quick start

```bash
# 1. Install (uv, as used by PyCharm)
uv sync --system-certs          # --system-certs: needed behind the corporate TLS proxy
#    or with pip:  pip install -r requirements.txt

# 2. Configure
cp .env.example .env            # defaults work as-is on the internal network

# 3. Check and run
uv run python -m aiact_rag check
uv run python -m aiact_rag ask "Must a detective be able to override the model's output?"
```

## Commands

| Command | What it does |
|---|---|
| `python -m aiact_rag check` | Shows which `.env` is used and tests both servers |
| `python -m aiact_rag index [--force]` | Builds the search index (happens automatically when needed) |
| `python -m aiact_rag retrieve "question"` | Shows which articles would be used, without calling the LLM |
| `python -m aiact_rag ask "question"` | Full answer plus sources |
| `python -m aiact_rag chat` | Interactive: keep asking questions |

From Python:

```python
from aiact_rag import RAGPipeline

rag = RAGPipeline()
result = rag.ask("Which logs must a high-risk AI system keep?")
print(result.answer)
for s in result.sources:
    print(s.article.citation, round(s.score, 3))
```

---

## How it works

Think of it as a librarian (search) and a writer (LLM).

**1. Chunking — once, then cached.**
Each article is split into pieces of about 300 tokens. Headings and the "Location / Source"
notes are removed first; they are the same in every article and would make every article look
relevant. Splits follow the numbered paragraphs (`**1.**`, `**2.**`, …). Each piece gets an id
like `art12-c1` (Article 12, chunk 1).

**2. Embedding — once, then cached.**
Every piece is turned into a vector (a list of numbers that captures its meaning) by the
embedding model and stored in `index/`. The index is rebuilt automatically when an article,
the embedding model or a chunking setting changes.

**3. Search — on every question.**
The question is turned into a vector the same way and compared with every piece. Each article
gets the score of its *best* piece. If you name an article ("article 14"), it is always
included.

**4. Whole articles to the LLM.**
The pieces are only used to *find* articles. The top 3 articles above the minimum score are
sent to the LLM **in full**, so it sees every paragraph and can cite precisely.

**5. Answer.**
The LLM gets fixed rules (answer only from the articles, cite every claim, say so if the
answer isn't there, never declare a feature "fully compliant") and writes the answer in the
language of the question.

```
question ─► embed ─► score 34 chunks ─► best chunk per article ─► top 3 full articles
                                                                          │
                              answer + sources ◄── LLM ◄── rules + articles + question
```

### Project layout

| Path | What it is |
|---|---|
| `aiact_rag/config.py` | Reads all settings from `.env` / environment variables |
| `aiact_rag/documents.py` | Loads the article and skill files |
| `aiact_rag/chunking.py` | Splits articles into pieces for search |
| `aiact_rag/embeddings.py` | Calls the embedding model |
| `aiact_rag/vector_store.py` | Stores the vectors in `index/` and searches them |
| `aiact_rag/retriever.py` | From question to the best articles |
| `aiact_rag/prompts.py` | The system prompt (rules) and how articles are put in the prompt |
| `aiact_rag/llm.py` | Calls the LLM |
| `aiact_rag/pipeline.py` | Connects all the steps |
| `aiact_rag/__main__.py` | The command line |
| `kennisbank/ai_act/` | The articles, one `.md` file each |
| `kennisbank/skills/` | Optional extra instructions for the LLM (see below) |
| `index/` | Generated search index — don't edit, safe to delete |

---

## Configuration

All settings live in `.env` (copied from `.env.example`, which documents every option).
`.env` is not committed to git. A variable set in your shell wins over `.env`, which is handy
for a one-off test:

```bash
RAG_TOP_K=5 uv run python -m aiact_rag retrieve "logging"
```

| Variable | Default | Meaning |
|---|---|---|
| `RAG_EMBED_BASE_URL` | `http://vllm-hansken.holmes.nl:8000/v1` | Embedding server |
| `RAG_EMBED_MODEL` | `google/embeddinggemma-300m` | Embedding model |
| `RAG_EMBED_API_KEY` | `EMPTY` | Only if the server uses `--api-key` |
| `RAG_EMBED_BATCH_SIZE` | `16` | Chunks per embedding request |
| `RAG_EMBED_DOCUMENT_TEMPLATE` | `title: {title} \| text: {text}` | Model-specific prompt for article pieces |
| `RAG_EMBED_QUERY_TEMPLATE` | `task: search result \| query: {question}` | Model-specific prompt for questions |
| `RAG_LLM_BASE_URL` | `http://vllm-hansken.holmes.nl:8003/v1` | LLM server |
| `RAG_LLM_MODEL` | `Qwen/Qwen4-35B-A3B-FP8` | LLM |
| `RAG_LLM_API_KEY` | `EMPTY` | Only if the server uses `--api-key` |
| `RAG_LLM_TEMPERATURE` | `0.1` | Low = factual and repeatable |
| `RAG_LLM_MAX_TOKENS` | `4096` | Maximum answer length |
| `RAG_LLM_ENABLE_THINKING` | `false` | Qwen thinking mode |
| `RAG_ANSWER_LANGUAGE` | `auto` | `auto` = language of the question, or e.g. `English` |
| `RAG_REQUEST_TIMEOUT` | `120` | Seconds before a server call gives up |
| `RAG_ARTICLES_DIR` | `kennisbank/ai_act` | Article files |
| `RAG_SKILLS_DIR` | `kennisbank/skills` | Skill files |
| `RAG_INDEX_DIR` | `index` | Where the index is stored |
| `RAG_CHUNK_MAX_TOKENS` | `300` | Max size of one piece |
| `RAG_CHARS_PER_TOKEN` | `3.0` | For estimating tokens from characters |
| `RAG_TOP_K` | `3` | Articles sent to the LLM |
| `RAG_MIN_SCORE` | `0.25` | Minimum similarity for an article to be used |

Relative paths are taken from the project root. To use a different settings file, set
`RAG_ENV_FILE=/path/to/file.env`.

If you change the embedding model, also change the two `RAG_EMBED_*_TEMPLATE` values to the
prompts that model expects.

---

## Adding knowledge

**Articles.** Put one Markdown file per article in `kennisbank/ai_act/`. The article number is
taken from the file name (`Article_16.md`), the title from the first `#` heading. Number the
paragraphs as `**1.**`, `**2.**`, …. Only article files go in this folder; any other `.md`
(such as a README) would be read as an article. The index updates by itself on the next run.

**Skills.** Markdown files in `kennisbank/skills/` are added to the LLM's instructions, not
searched. Use them for things like "how Hansken features are described" or a fixed answer
format.

---

## Tips and known limits

- **Check the search before the answer.** `retrieve` shows which articles and passages were
  found and their scores. If the right article is missing, the answer can't be right.
- **Dutch questions match less strongly**, because the articles are in English. They work, but
  scores are lower (around 0.3 instead of 0.5–0.7). If a Dutch question finds nothing, lower
  `RAG_MIN_SCORE` a little or ask in English.
- **Only Articles 8–15 are included.** Questions about, for example, how long logs must be
  kept (Art. 19 / 26) or whether a system is high-risk at all (Art. 6 / Annex III) can't be
  answered; the assistant will say so.
- **Don't edit `index/`.** It is generated; delete it or run `index --force` if it looks wrong.
