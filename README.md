# Executive Assistant

A local AI chatbot that acts as an executive assistant over your Google Calendar and Gmail:
full CRUD on both, a daily 09:00 brief of the day's key meetings and emails, and a persistent
memory that accumulates important facts and updates with every interaction.

Built with **FastAPI** (backend), **LangChain + LangGraph** (the tool-calling agent, on
**Gemini**), **SQLite** (conversation persistence + daily brief cache), a plain **Markdown file**
(long-term memory), **APScheduler** (the daily brief job), and a plain **HTML/JS** frontend (no
build step).

## Architecture

```
Browser (frontend/)
   │  GET /, /api/brief/today, POST /api/chat
   ▼
FastAPI app (backend/app/main.py)
   │
   ├── Google OAuth creds (app/auth/) ──► Calendar + Gmail services (app/services/)
   │                                             ▲
   ├── LangGraph agent (app/llm/) ────────────────┘  (tools call the services directly)
   │        │
   │        ├── Chat model (app/llm/model_factory.py) — Gemini via LangChain, swappable
   │        ├── Tools (app/llm/tools.py) — @tool-wrapped service methods, incl. `remember`
   │        └── Checkpointer (SqliteSaver) — conversation state per thread_id
   │
   ├── Memory (app/memory/memory_file.py) ──► data/memory.md (plain text, no index)
   │
   └── Scheduler (app/brief/) ──► fires at 09:00, writes a daily_briefs row
```

`data/assistant.db` holds two independent pieces of state that happen to share a file but not a
schema: the LangGraph checkpointer's own tables (conversation history per thread, which
`app/db.py` never touches) and `daily_briefs` (which `app/db.py` owns). Long-term memory isn't in
a database at all — it's the single plain-text file `data/memory.md`.

## Project structure

```
backend/
  app/
    main.py                   FastAPI app; lifespan wires everything together once at startup
    config.py                 All settings, loaded from .env; normalizes paths to absolute
    db.py                     SQLite schema for daily_briefs (the only table this app owns)
    models.py                 Pydantic request/response schemas
    auth/google_oauth.py      OAuth: interactive flow (scripts) vs silent-only (server)
    services/
      calendar_service.py     Calendar CRUD wrapper (list/get/create/update/delete)
      gmail_service.py        Gmail CRUD wrapper (search/get/send/draft/label/trash)
    llm/
      model_factory.py        Returns a LangChain chat model by provider name (Gemini default)
      tools.py                @tool-wrapped service methods - schemas auto-derived
      agent.py                Builds the LangGraph agent - see its docstring for the internals
      message_utils.py        Extracts plain text from provider-specific message content
    memory/
      memory_file.py           Read/append/rewrite data/memory.md - no index, no retrieval
    brief/
      generator.py              Pulls today's data, scores importance, summarizes via LLM
      scheduler.py               APScheduler cron (09:00) + startup catch-up
    api/
      routes_chat.py / routes_brief.py / routes_health.py
  scripts/
    run_oauth_flow.py          One-time interactive Google consent
    verify_calendar.py         Standalone Calendar CRUD smoke test
    verify_gmail.py            Standalone Gmail smoke test
    chat_repl.py                Terminal chat loop against the real agent, no web server
  requirements.txt
  .env.example
frontend/
  index.html                   Brief card + floating chat widget
  static/app.js, style.css
credentials/                   client_secret.json, token.json (gitignored)
data/                           assistant.db + memory.md (both gitignored - real personal data)
```

## Setup

### 1. Prerequisites
- Python 3.11+
- A Google account (ideally a throwaway/test one, not your primary inbox, for a demo)
- A Gemini API key

### 2. Google Cloud Console
1. Create/select a project at [console.cloud.google.com](https://console.cloud.google.com).
2. **APIs & Services → Library** → enable **Gmail API** and **Google Calendar API**.
3. **APIs & Services → OAuth consent screen → Audience** tab:
   - User type: **External**
   - Publishing status: **Testing** (deliberate — see [Design decisions](#design-decisions--trade-offs) below for why this, not Production)
   - Test users: add the Google account you'll actually sign in with
4. **APIs & Services → Credentials → Create Credentials → OAuth client ID**:
   - Application type: **Desktop app**
   - Download the JSON, save it as `credentials/client_secret.json`

### 3. Gemini API key
Get one from [Google AI Studio](https://aistudio.google.com/apikey).

### 4. Install
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
# edit backend/.env - at minimum set GEMINI_API_KEY
```

### 5. First-time OAuth consent (one-time, opens a browser)
```bash
python backend/scripts/run_oauth_flow.py
```

### 6. Run
```bash
cd backend && uvicorn app.main:app --port 8000
```
Open **http://127.0.0.1:8000** — the floating chat bubble is bottom-right, the brief card is at
the top (generated on first startup if today's doesn't exist yet; otherwise cached).

## Using it

Ask it things like:
- "What's on my calendar today?"
- "Create a 30 minute event called Project Review tomorrow at 2pm"
- "Search my inbox for anything from X and summarize it"
- "Send an email to X about Y"
- "Remember that I prefer afternoon meetings" (it will recall this in later conversations, even new ones)

## How it works

**The agent loop** (`app/llm/agent.py`): `create_react_agent` compiles a small graph implementing
ReAct (Reason → Act → Observe): an `agent` node calls the model with tools bound; if the response
has tool calls, a `tools` node executes them against the real Calendar/Gmail services and feeds
results back; this repeats until the model gives a final answer. No custom "max iterations" -
LangGraph's own `recursion_limit` bounds it. A `SqliteSaver` checkpointer persists the full
message state per `thread_id`, which is how a conversation survives across HTTP requests and
process restarts. The system prompt is rebuilt fresh on every turn (via a callable `prompt`, not a
static string) so today's actual date/time and relevant memory can be injected without polluting
the persisted history with a duplicate system message each turn. Full detail is in that file's
docstring - it's written to double as interview prep.

**Memory** (`app/memory/memory_file.py`): a single plain-text file, `data/memory.md`, with no
index and no retrieval step at all. Its whole content is read and injected into the system
prompt on every turn (see `agent.py`'s `build_prompt`), so the model always sees everything it
has written down so far. There's no separate background process deciding what's worth
remembering - the agent itself calls a `remember` tool (`app/llm/tools.py`) mid-conversation when
*it* judges something durable (a preference, a contact, a commitment), and the tool just appends
a timestamped line to the file. Because the model sees the full file before deciding to write,
it has what it needs to avoid obvious duplicates itself - there's no enforced dedup algorithm in
code, that judgment is delegated to the model (a real trade-off: simpler, but not guaranteed).

**Daily brief** (`app/brief/`): an APScheduler cron job fires at 09:00, plus a startup check that
generates today's brief immediately if it's missing (so a closed laptop at 9am doesn't mean no
brief all day). It scores each unread email with a free metadata heuristic (VIP sender or shares
today's meeting: +3, Gmail-flagged important/starred: +2, urgency keyword in subject: +1, looks
like bulk mail: -1), summarizes the top ones plus today's events via the LLM, and - separately -
makes one more LLM call handing the model its own current `memory.md` plus today's new data,
asking for the full updated file back. That single call does the same job extraction+merge+dedup
would otherwise need multiple steps for: the model decides what's new, what contradicts something
existing, and what to leave alone, in one pass, the same way the `remember` tool works for chat.

## Verification scripts

| Script | What it proves |
|---|---|
| `verify_calendar.py` | Real Calendar list/create/get/delete round trip |
| `verify_gmail.py` | Real Gmail list + MIME parsing |
| `chat_repl.py` | The agent loop + tool calls + multi-turn chaining + the `remember` tool, from a terminal |

## Design decisions & trade-offs

- **LangGraph's `create_react_agent`, not a hand-rolled loop.** Chosen to demonstrate fluency
  with a widely-used framework; the trade-off is needing to actually understand its internals
  (see "How it works" above) rather than code you wrote line-by-line.
- **A plain Markdown file for memory, not a database.** Earlier versions of this used SQLite +
  FTS5 for keyword search over individual facts; that raised its own question (why not a vector
  DB?) and needed a real explanation either way. The simpler design sidesteps the question
  entirely: there's no search at all, the model just reads the whole file every turn and decides
  for itself what's already covered. It also moves the "is this a duplicate?" decision from a
  hand-written algorithm (string-similarity thresholds, an ambiguous middle band needing an extra
  LLM call) to the one thing already good at this judgment call - the model itself, with the
  current file in front of it. The real trade-off: this doesn't scale forever. Once the file
  gets large enough that re-reading all of it every turn is slow or dilutes the model's
  attention, that's the point to add retrieval back - it was removed for simplicity at this
  scale, not because retrieval is wrong in general.
- **Gmail "delete" = move to Trash, not permanent delete.** `gmail.modify` (the scope actually
  requested) covers trash/archive/label/send/draft - everything needed - without requesting the
  much broader `https://mail.google.com/` scope that permanent deletion requires.
- **OAuth consent screen in "Testing," not "Production."** `gmail.modify` is a Google-classified
  restricted scope; Production mode would trigger verification/security-assessment requirements
  even for a single real user. Testing mode skips that entirely for added test users, at the cost
  of refresh tokens expiring every 7 days (just rerun `run_oauth_flow.py` if that happens).
- **No in-app OAuth flow.** The one-time terminal script is simpler for a local single-user app;
  `/api/health`'s `needs_auth` field tells you if it's needed again.

## Known limitations (out of scope for this version)

- Single hardcoded conversation thread server-side default (`conversation_id="default"`) - no
  multi-conversation UI.
- No confirmation step before destructive actions (delete event, trash email, send email execute
  immediately once the model decides to call the tool).
- No retrieval/search over memory at all - the whole `memory.md` file is read every turn, which
  stops scaling once it grows large (no pagination, no size cap, no eviction).
- No enforced dedup on memory writes - the `remember` tool just appends; avoiding duplicates
  relies on the model noticing it already wrote something similar, not on code that guarantees it.
- No production hardening (HTTPS, auth, rate limiting) - this is a local, single-user app bound
  to `localhost`.
- True permanent Gmail deletion isn't exposed as a tool (see above).

## Troubleshooting

- **"app has not completed verification... access_denied"** - the signed-in Google account isn't
  on the OAuth consent screen's Test users list (Audience tab), or you're signed into a different
  account than the one you added.
- **Refresh token stops working after ~7 days** - expected in Testing publishing status; rerun
  `python backend/scripts/run_oauth_flow.py`.
- **`/api/health` shows `needs_auth`** - same fix: rerun the OAuth script (the server never opens
  a browser itself).
- **Gemini model name** - `GEMINI_MODEL` in `.env` is a best guess at build time; verify/update
  current model names with:
  ```bash
  python -c "from google import genai; c = genai.Client(api_key='YOUR_KEY'); [print(m.name) for m in c.models.list()]"
  ```
