# Pipeline Flow

What the AMS agent does today with one question, step by step. This is a
quick reference: one row per step, and the settings by name, with their
values in [config.py](src/ams_agent/config.py).

- The other options for each step: [AGENT_APP_PLAYBOOK.md](../AGENT_APP_PLAYBOOK.md)
- Why each piece was added, walk by walk: [BUILD_STEPS.md](BUILD_STEPS.md)
- Every prompt a model reads (agent, guard, reviewer, judge) and the
  allow-list: [prompts.py](src/ams_agent/prompts.py)

**Keep it current:** a change that adds, removes or reorders a step
updates its row here in the same change.

---

## 1. One question's path

A step that uses more than one file branches off (`├╌╌`): each file and
its job.

```text
 sign-in (once, app.py)                                        code
    ├╌╌ context.py ╌╌╌ who is asking: ID, roles (employee / manager / hr),
    │                  their employment record for the prompt
    └╌╌ memory.py ╌╌╌╌ their chat ID (one chat per person); reopens a
                       saved chat and a booking waiting for Confirm
        │
 question typed (app.py)
        │
 ① Request limits    limits.py             code     too long / too fast → refused
        │
 ② Brakes start      middleware/budget.py  code     clock + counters for this question
        │
 ③ Topic guard       middleware/topic_guard.py   1 call   off-topic → fixed reply, run ends
        │   └╌╌ prompts.py ╌╌ its prompt + the allow-list (TOPICS) it checks against
        │
 ④ Agent loop        agent.py              calls    model ⇄ tools until it answers
        │   before each model call, in this order:
        │   ├╌╌ budget.py ╌╌╌╌╌╌╌ over a budget → fixed reply, stop (checked first)
        │   ├╌╌ summarisation ╌╌╌ shorten a long chat (a model call, long chats only)
        │   ├╌╌ prompt (agent.py) ╌╌ fixed instructions (prompts.py) + who's asking (context.py)
        │   │                        + saved preferences (memory.py)
        │   ├╌╌ permissions.py ╌╌ hide tools the asker's roles can't use
        │   ├╌╌ resilience.py ╌╌╌ retry what can pass, then the backup model
        │   └╌╌ prompt cache ╌╌╌╌ tools + prompt re-read at 10% of the price
        │   each tool call:
        │   ├╌╌ permissions.py ╌╌╌╌╌╌╌╌╌ whose records may be read
        │   ├╌╌ tools/records.py ╌╌╌╌╌╌╌ fixed SQL on hr.sqlite (db.py)
        │   ├╌╌ tools/policy_search.py ╌ handbook search (ams-assistant)
        │   └╌╌ tools/leave_booking.py ╌ checks, pause for Confirm / Cancel, save
        │
 ⑤ Reviewer          middleware/review.py        1 call   draft missing a fact → sent back once
        │
 ⑥ Output check      middleware/output_check.py  code     quotes the prompt → safe reply
        │
 ⑦ Shown             respond.py            code     names next to IDs, thumbs
        │
 ⑧ After
            ├╌╌ observability/quality.py ╌╌ background checks + thumbs → quality.sqlite + scores
            └╌╌ observability/tracing.py ╌╌ the whole run as one Langfuse trace
```

Model calls: ③ and ⑤ always make one call. ④ makes one per round
(usually 2: ask for tools, then answer). Everything else is code.

---

## 2. Each step

| # | Step | Code or model | What it does | Main settings | If it fails |
|---|---|---|---|---|---|
| – | Sign-in | code ([context.py](src/ams_agent/context.py)) | Looks up the employee, gives roles (employee, manager, hr), fixes one chat ID per person | `HR_DEPARTMENT` | Unknown ID → not signed in |
| ① | Request limits | code ([limits.py](src/ams_agent/limits.py)) | Refuses a message that is too long or a person asking too fast | `MAX_MESSAGE_CHARS` 2,000, `MAX_QUESTIONS_PER_MINUTE` 10 | – (app only, not in evals) |
| ② | Brakes | code ([budget.py](src/ams_agent/middleware/budget.py)) | Starts the clock; before every model call checks the budget for this question | `MAX_MODEL_CALLS` 5, `MAX_TOOL_CALLS` 8, `MAX_SECONDS` 90, `MAX_TOKENS` 30,000 | Over a budget → `STOP_REPLY`, run ends |
| ③ | Topic guard | **1 model call**: GUARD ([topic_guard.py](src/ams_agent/middleware/topic_guard.py)) | Reads the question + recent chat, answers on-topic yes / no against the allow-list (`TOPICS`, [prompts.py](src/ams_agent/prompts.py)) | `GUARD_MESSAGES` 5 | Off-topic → `OFF_TOPIC_REPLY`. Guard fails → backup model; both fail → question goes on (fail open) |
| ④a | Budget check | code ([budget.py](src/ams_agent/middleware/budget.py)) | First, before every model call: the budgets started in ② (model calls, seconds, tokens) | see ② | Over a budget → `STOP_REPLY`, run ends |
| ④b | Shorten long chat | model call, long chats only: SUMMARY | Old part of the chat → a summary | `SUMMARY_AT_TOKENS` 8,000, `SUMMARY_KEEP_MESSAGES` 20 | – |
| ④c | Prompt | code (`with_asker`, [agent.py](src/ams_agent/agent.py)) | Builds the prompt before each model call: `SYSTEM_PROMPT` (fixed, [prompts.py](src/ams_agent/prompts.py)) + the asker line (`about_asker`, [context.py](src/ams_agent/context.py), from the sign-in details) + saved preferences ([memory.py](src/ams_agent/memory.py)) | – | – |
| ④d | Tools by role | code (`offer_by_role`, [permissions.py](src/ams_agent/permissions.py)) | Hides tools the asker's roles can't use (`get_team`: managers) | `TOOL_ROLES` | – |
| ④e | Recovery | code ([resilience.py](src/ams_agent/middleware/resilience.py)) | Retries errors that can pass, then switches to the backup model; breaker skips a model that keeps failing | `AGENT.retries` 2, `BREAKER_FAILURES` 3, `BREAKER_SECONDS` 600 | Both models fail → plain error message |
| ④f | Prompt cache | code (LangChain middleware) | Marks tools, prompt and chat so far, so the next call reads them at 10% of the price | `PROMPT_CACHE_TTL` 5m | Backup (not Claude): no caching |
| ④g | **Agent model** | **model calls**: AGENT | Picks tools, reads their results, writes the answer | `AGENT`: Haiku 5.5, adaptive thinking, 60 s, `max_output` 16,000 | See ④e |
| ④h | Tool call | code ([tools/](src/ams_agent/tools/)) | Permission check first (`permissions.target()`), then fixed SQL, the handbook search or the booking | `TOOL_RETRIES` 1, `SEARCH_TIMEOUT` 30 s | Keeps failing → a message the model reads ("unavailable right now") |
| ④i | Booking pause | code ([leave_booking.py](src/ams_agent/tools/leave_booking.py)) | Checks dates + handbook rules, then pauses: the app shows Confirm / Cancel; saves only after a yes | – | Cancel → nothing saved |
| ⑤ | Reviewer | **1 model call per draft**: REVIEWER ([review.py](src/ams_agent/middleware/review.py)) | Sees the question, tool results and draft (not the agent's reasoning); approves or sends a note back | `REVIEW_ROUNDS` 1, `REVIEW_EARLIER_TURNS` 2 | Reviewer fails → draft goes out (fail open). Backup answers aren't reviewed |
| ⑥ | Output check | code ([output_check.py](src/ams_agent/middleware/output_check.py)) | Answer holding the hidden marker or 8 words in a row from the prompt → replaced | `LEAK_WORDS` 8 | Leak → `SAFE_REPLY` |
| ⑦ | Shown | code ([respond.py](src/ams_agent/respond.py)) | Puts names next to employee IDs; turns errors into plain messages | – | – |
| ⑧ | After the answer | code ([quality.py](src/ams_agent/observability/quality.py), [tracing.py](src/ams_agent/observability/tracing.py)) | 7 background checks + thumbs → `data/quality.sqlite` and Langfuse scores; the whole run is one trace | `TRACE_APP`, `QUALITY_KEEP_DAYS` 30 | Langfuse down → not traced, never an error |

---

## 3. The tools (15)

Every record tool takes an optional `employee` (a name or ID) and runs
the permission check first: your own records for everyone, your reports'
for managers, everyone's for hr.

| Tool | What it returns | Reads | Who can use it | Writes? |
|---|---|---|---|---|
| `get_profile` | Employment record: job, grade, office, manager, status | employees | everyone | no |
| `get_leave_balance` | This year's leave balance by type | leave_balances | everyone | no |
| `get_leave_requests` | Leave requests, newest first | leave_requests | everyone | no |
| `get_projects` | Project assignments, current first | project_assignments, projects | everyone | no |
| `get_pay` | Pay history, newest first | salaries | everyone | no |
| `get_ratings` | Yearly performance ratings | ratings | everyone | no |
| `get_expense_claims` | Expense claims, newest first | expense_claims | everyone | no |
| `get_assets` | Equipment issued | assets | everyone | no |
| `get_tickets` | IT service desk tickets, newest first | servicedesk_tickets | everyone | no |
| `get_trainings` | Assigned trainings, open first | trainings | everyone | no |
| `get_team` | The manager's direct reports | employees | **managers only** (hidden from others) | no |
| `search_policies` | Top handbook sections (Qdrant + reranker, from ams-assistant) | the handbooks | everyone | no |
| `submit_leave_request` | Books leave after Confirm | leave_balances, leave_requests, holidays | everyone, **for themselves only** | **yes**: leave_requests, leave_balances |
| `remember_preference` | Saves how to answer (short / detailed) | – | everyone, for themselves | yes: preferences store |
| `forget_preferences` | Forgets saved preferences | – | everyone, for themselves | yes: preferences store |

Bank, PAN, Aadhaar and SSN (employee_private) have no tool, on purpose.

---

## 4. Models and calls per question

| Job | Model | Thinking | When | Calls per question* | Cost per question* |
|---|---|---|---|---|---|
| guard | Haiku 5.5 | off | every question | 1 | $0.0001 |
| agent | Haiku 5.5 | adaptive | every round of the loop | ~2.4 | $0.0007 |
| reviewer | Haiku 5.5 | off | each draft answer | ~0.9 | $0.0003 |
| summary | Haiku 5.5 | adaptive | long chats only (app) | rare | – |
| backup | Gemini 3.5 Flash-Lite | default | a failing guard or agent call (app) | 0 normally | free tier |
| judge | Gemma 4 | – | evals with `--judge` only | – | free |

\* From the baseline full run (`run-20261128-114113.json`, 49 questions):
about 4 model calls and **$0.0011** per question; $0.053 for the run.

---

## 5. App vs evals

| | App | Evals (`run_evals.py`) |
|---|---|---|
| Request limits ① | yes | no (they test the agent, not the app) |
| Backup model | yes | no (`fallback=False`: measure the main model) |
| Chats | on disk (`data/chats.sqlite`, 30 days) | in memory, a clean database per question |
| Booking Confirm | the person clicks | `confirm` column in questions.csv |
| Checks after ⑧ | background checks + thumbs | graded by code (+ judge with `--judge`) |
| Langfuse | one trace per question, env `development` | full runs only: one experiment, env `sdk-experiment` |

---

## 6. MCP: our tools for outside apps, and our agent as a client

[mcp_server.py](src/ams_agent/mcp_server.py) publishes the read tools
over MCP. An outside app's own model picks the tools and writes the
answer, so none of steps ① to ⑧ run: only the tool calls (④h) and
their permission checks.

| | Our app | Through MCP |
|---|---|---|
| Who is asking | sign-in → `context_for` | stdio: `AMS_EMPLOYEE_ID`; HTTP: each request's login token → `context_for` |
| Tools | all 15 | the 12 in `READ_TOOLS` (`get_team`: managers only, `may_use`) |
| Permission check | `permissions.target()` | the same |
| Instructions | `SYSTEM_PROMPT` + asker line | `MCP_INSTRUCTIONS` ([prompts.py](src/ams_agent/prompts.py)) + `asker_facts` |
| Booking, preferences | yes | no: booking needs our Confirm pause; preferences need our store |
| Guard, reviewer, output check, tracing | yes | no: the outside app answers |

Two ways to run it:

- **stdio**, for an app on this laptop (Claude Code): the app starts it,
  one person per process.
  `AMS_EMPLOYEE_ID=AMS-1015 uv run python -m ams_agent.mcp_server`
- **HTTP**, one service for everyone at `MCP_URL` (127.0.0.1 only):
  `uv run python -m ams_agent.mcp_server --http`. Each request carries a
  login token (`Authorization: Bearer ...`). Dev tokens (`DevTokens`):
  an employee ID is that person's token, and `MCP_AGENT_TOKEN` may list
  the tools but not run them. In production, the company login would
  sign the tokens and `DevTokens` would check the signature.

**Our agent as an MCP client** (`TOOLS_FROM_MCP`, off by default):
[tools/mcp_client.py](src/ams_agent/tools/mcp_client.py) lists the
read tools from the HTTP server and sends each call with the asker's
token. Booking and preferences stay imported. It's off because, for
tools in our own code, importing is simpler and faster; MCP pays off
for tools another team or company runs. Start the HTTP server first.
