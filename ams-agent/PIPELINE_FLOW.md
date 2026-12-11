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
                       saved chat and a write waiting for Confirm
        │
 question typed (app.py)
        │
 ① Request limits    limits.py             code     too long / too fast → refused
        │
 ② Brakes start      middleware/budget.py  code     clock + counters for this question
        │
 ②b Personal data    middleware/personal_data.py  code  phone, email, ID / bank numbers → [PHONE_1]…
        │   └╌╌ pii.py ╌╌ Presidio finds them; the chat's vault keeps the real values
        │
 ③ Topic guard       middleware/topic_guard.py   1 call   off-topic → fixed reply, run ends
        │   └╌╌ prompts.py ╌╌ its prompt + the allow-list (TOPICS) it checks against
        │
 ③b Router (off)     middleware/router.py        1 call   picks 1-2 routes; the agent sees only their tools
        │   └╌╌ config.py ╌╌ ROUTES: each route's description + tools; ROUTING switch
        │
 ④ Agent loop        agent.py              calls    model ⇄ tools until it answers
        │   before each model call, in this order:
        │   ├╌╌ budget.py ╌╌╌╌╌╌╌ over a budget → fixed reply, stop (checked first)
        │   ├╌╌ loop_fingerprint.py ╌ 2 repeated calls this question → fixed reply, stop
        │   ├╌╌ summarisation ╌╌╌ shorten a long chat (a model call, long chats only)
        │   ├╌╌ prompt (agent.py) ╌╌ fixed instructions (prompts.py) + who's asking (context.py)
        │   │                        + saved preferences (memory.py) + PII_NOTE if anything was hidden
        │   ├╌╌ router.py ╌╌╌╌╌╌╌ keep only the question's routes' tools (ROUTING on)
        │   ├╌╌ permissions.py ╌╌ hide tools the asker's roles can't use
        │   ├╌╌ resilience.py ╌╌╌ retry what can pass, then the backup model
        │   └╌╌ prompt cache ╌╌╌╌ tools + prompt re-read at 10% of the price
        │   each tool call:
        │   ├╌╌ loop_fingerprint.py ╌╌╌╌ same tool + inputs as earlier → not run, earlier result
        │   ├╌╌ retry ╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌ reads: 1 retry; writes: none (they may have gone through)
        │   ├╌╌ permissions.py ╌╌╌╌╌╌╌╌╌ whose records may be read
        │   ├╌╌ tools/records.py ╌╌╌╌╌╌╌ fixed SQL on hr.sqlite (db.py)
        │   ├╌╌ tools/policy_search.py ╌ handbook search (ams-assistant)
        │   ├╌╌ tools/leave_booking.py ╌ checks, pause for Confirm / Cancel, save
        │   ├╌╌ tools/approvals.py ╌╌╌╌╌ a manager decides leave: same pause
        │   └╌╌ tools/hr_cases.py ╌╌╌╌╌╌ a person takes over (HR case): same pause
        │
 ⑤ Reviewer          middleware/review.py        1 call   draft missing a fact → sent back once
        │
 ⑥ Output check      middleware/output_check.py  code     quotes the prompt → safe reply
        │
 ⑦ Shown             respond.py, pii.py    code     names next to IDs, real values for placeholders, thumbs
        │
 ⑧ After
            ├╌╌ observability/quality.py ╌╌ background checks + thumbs → quality.sqlite + scores
            └╌╌ observability/tracing.py ╌╌ the whole run as one Langfuse trace, personal values masked
```

Model calls: ③ and ⑤ always make one call; ③b one more when ROUTING is on. ④ makes one per round
(usually 2: ask for tools, then answer). Everything else is code.

---

## 2. Each step

| # | Step | Code or model | What it does | Main settings | If it fails |
|---|---|---|---|---|---|
| – | Sign-in | code ([context.py](src/ams_agent/context.py)) | Looks up the employee, gives roles (employee, manager, hr), fixes one chat ID per person | `HR_DEPARTMENT` | Unknown ID → not signed in |
| ① | Request limits | code ([limits.py](src/ams_agent/limits.py)) | Refuses a message that is too long or a person asking too fast | `MAX_MESSAGE_CHARS` 2,000, `MAX_QUESTIONS_PER_MINUTE` 10 | – (app only, not in evals) |
| ② | Brakes | code ([budget.py](src/ams_agent/middleware/budget.py)) | Starts the clock; before every model call checks the budget for this question | `MAX_MODEL_CALLS` 5, `MAX_TOOL_CALLS` 8, `MAX_SEARCHES` 3 (handbook searches), `MAX_SECONDS` 90, `MAX_TOKENS` 30,000 | Over a budget → `STOP_REPLY`, run ends |
| ②b | Personal data | code ([personal_data.py](src/ams_agent/middleware/personal_data.py), [pii.py](src/ams_agent/pii.py)) | Before any model or trace step sees the question: phone numbers, emails, card, bank, PAN, Aadhaar, UAN and SSN numbers → `[PHONE_1]`-style placeholders, for good in the chat; the real values in the chat's vault (state, never in the output). Names and employee IDs stay | `PII_KINDS`, `PII_MIN_SCORE` 0.4, `PII_PHONE_REGIONS` | A format no pattern knows gets through |
| ③ | Topic guard | **1 model call**: GUARD ([topic_guard.py](src/ams_agent/middleware/topic_guard.py)) | Reads the question + recent chat, answers on-topic yes / no against the allow-list (`TOPICS`, [prompts.py](src/ams_agent/prompts.py)) | `GUARD_MESSAGES` 5 | Off-topic → `OFF_TOPIC_REPLY`. Guard fails → backup model; both fail → question goes on (fail open) |
| ③b | Router (**off** by default) | **1 model call**: ROUTER ([router.py](src/ams_agent/middleware/router.py)) | Sorts the question into at most 2 routes (leave, pay, expenses, …); before each model call only those routes' tools + `ALWAYS_TOOLS` are offered. Shown as "🧭 Route" in the app. See section 4 | `ROUTING`, `ROUTES`, `MAX_ROUTES` 2, `ALWAYS_TOOLS` | Unsure, too many routes or the call fails → `general` = every tool (fail open) |
| ④a | Budget check | code ([budget.py](src/ams_agent/middleware/budget.py)) | First, before every model call: the budgets started in ② (model calls, seconds, tokens) | see ② | Over a budget → `STOP_REPLY`, run ends |
| ④a2 | Loop fingerprint | code ([loop_fingerprint.py](src/ams_agent/middleware/loop_fingerprint.py)) | Each read tool call gets a fingerprint: a hash of the tool name + inputs (lower case, no punctuation, words sorted). The same fingerprint already settled in this question → not run; the model gets the earlier result + "answer or change the inputs". Worked out from this question's messages: errors are never kept (a database that was down may be up), a write clears the list. Shown as "🔁 Loop fingerprint" | `MAX_REPEATS` 2 | 2 repeats → `STOP_REPLY` (reason `repeated_calls`), run ends |
| ④b | Shorten long chat | model call, long chats only: SUMMARY | Old part of the chat → a summary | `SUMMARY_AT_TOKENS` 8,000, `SUMMARY_KEEP_MESSAGES` 20 | – |
| ④c | Prompt | code (`with_asker`, [agent.py](src/ams_agent/agent.py)) | Builds the prompt before each model call: `SYSTEM_PROMPT` (fixed, [prompts.py](src/ams_agent/prompts.py)) + the asker line (`about_asker`, [context.py](src/ams_agent/context.py), from the sign-in details) + saved preferences ([memory.py](src/ams_agent/memory.py)) + `PII_NOTE` when ②b hid something | – | – |
| ④d | Tools by role | code (`offer_by_role`, [permissions.py](src/ams_agent/permissions.py)) | Hides tools the asker's roles can't use (`get_team`, leave approval: managers; the case queue: hr) | `TOOL_ROLES` | – |
| ④e | Recovery | code ([resilience.py](src/ams_agent/middleware/resilience.py)) | Retries errors that can pass, then switches to the backup model; breaker skips a model that keeps failing | `AGENT.retries` 2, `BREAKER_FAILURES` 3, `BREAKER_SECONDS` 600 | Both models fail → plain error message |
| ④f | Prompt cache | code (LangChain middleware) | Marks tools, prompt and chat so far, so the next call reads them at 10% of the price | `PROMPT_CACHE_TTL` 5m | Backup (not Claude): no caching |
| ④g | **Agent model** | **model calls**: AGENT | Picks tools, reads their results, writes the answer | `AGENT`: Haiku 5.5, adaptive thinking, 60 s, `max_output` 16,000 | See ④e |
| ④h | Tool call | code ([tools/](src/ams_agent/tools/)) | Permission check first (`permissions.target()`), then fixed SQL, the handbook search or the booking | `TOOL_RETRIES` 1 (reads only), `SEARCH_TIMEOUT` 30 s | A read keeps failing, or the search times out → an error result the model reads ("unavailable right now"). A write fails → no retry; "it may or may not have been saved; calling again is safe" (each write finds its own twin: booking, decision, case) |
| ④i | Confirm pause | code ([leave_booking.py](src/ams_agent/tools/leave_booking.py), [approvals.py](src/ams_agent/tools/approvals.py), [hr_cases.py](src/ams_agent/tools/hr_cases.py)) | Every write checks first, then pauses: the app shows the exact action with Confirm / Cancel; saves only after a yes | – | Cancel → nothing saved |
| ⑤ | Reviewer | **1 model call per draft**: REVIEWER ([review.py](src/ams_agent/middleware/review.py)) | Sees the question, tool results and draft (not the agent's reasoning); approves or sends a note back | `REVIEW_ROUNDS` 1, `REVIEW_EARLIER_TURNS` 2 | Reviewer fails → draft goes out (fail open). Backup answers aren't reviewed |
| ⑥ | Output check | code ([output_check.py](src/ams_agent/middleware/output_check.py)) | Answer holding the hidden marker or 8 words in a row from the prompt → replaced | `LEAK_WORDS` 8 | Leak → `SAFE_REPLY` |
| ⑦ | Shown | code ([respond.py](src/ams_agent/respond.py), [pii.py](src/ams_agent/pii.py)) | Puts names next to employee IDs and the real values back for placeholders (`restore`, with the chat's vault); turns errors into plain messages | – | – |
| ⑧ | After the answer | code ([quality.py](src/ams_agent/observability/quality.py), [tracing.py](src/ams_agent/observability/tracing.py)) | 9 background checks (incl. `repeated_call`, `cancelled` at Confirm) + thumbs → `data/quality.sqlite` and Langfuse scores; the whole run is one trace, every step masked (`pii.mask_trace`: values → `[PHONE]`, vault → `[hidden]`); app traces older than 30 days deleted at app start (`delete_old_traces`; eval runs kept) | `TRACE_APP`, `QUALITY_KEEP_DAYS` 30, `TRACE_KEEP_DAYS` 30 | Langfuse down → not traced, never an error |

---

## 3. The tools (20)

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
| `get_requests_to_approve` | Pending leave waiting for the manager | leave_requests | **managers only** | no |
| `decide_leave_requests` | Approves / rejects them after Confirm (days: pending → used, or freed) | leave_requests, leave_balances | **managers only**, their reports' requests only | **yes**: leave_requests, leave_balances |
| `hand_to_hr` | Opens an HR case after Confirm (a person takes over) | hr_cases | everyone | **yes**: hr_cases |
| `get_open_cases` | Open HR cases, oldest first (typed values hidden again) | hr_cases | **hr only** | no |
| `close_hr_case` | Closes a case with a resolution after Confirm | hr_cases | **hr only**, never their own case | **yes**: hr_cases |
| `submit_leave_request` | Books leave after Confirm | leave_balances, leave_requests, holidays | everyone, **for themselves only** | **yes**: leave_requests, leave_balances |
| `remember_preference` | Saves how to answer (short / detailed) | – | everyone, for themselves | yes: preferences store |
| `forget_preferences` | Forgets saved preferences | – | everyone, for themselves | yes: preferences store |

Bank, PAN, Aadhaar and SSN (employee_private) have no tool, on purpose.

---

## 4. Choosing tools: three approaches

How many tools the model sees on each call. We use **1** now; **2** is
built, behind a switch, to compare in the evals; **3** is for much
bigger tool sets.

| | 1. All tools (**ours, on**) | 2. Intent routing (**built, off**) | 3. Tool search (not built) |
|---|---|---|---|
| How | every call lists every tool the asker's roles allow | one small call sorts the question into routes ([router.py](src/ams_agent/middleware/router.py)); the agent gets only those routes' tools | most tools are hidden (`defer_loading`); the model calls a search tool ("sick leave balance"), which matches tool names + descriptions (regex or BM25 keywords, or embeddings) and loads the best 3-5 |
| Who picks | the model, from everything | code, from the router's answer, before the agent | the model, while working |
| Extra cost | none | one cheap call per question | a round trip per search |
| Prompt cache | whole: the tool list never changes | hits only within the same route | stays whole: found tools are added after it |
| What can go wrong | many tools → worse picks, more tokens | a wrong route hides a needed tool → `general` fallback, 2 routes for a two-part question, `ALWAYS_TOOLS` | a badly named or described tool is never found |
| Fits | up to a few dozen tools (most agents) | a few clear domains, or specialist prompts / agents per domain | hundreds of tools (many MCP servers); Claude Code works this way |

Route check, the real router on the 49 eval questions against the
tools each used in the baseline run: 0 of 49 missing a tool, 7.8 tools
offered on average instead of 20 (after two map fixes: ODC access needs
`get_tickets`; a colleague question can need `get_team`).

---

## 5. Models and calls per question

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

## 6. App vs evals

| | App | Evals (`run_evals.py`) |
|---|---|---|
| Request limits ① | yes | no (they test the agent, not the app) |
| Backup model | yes | no (`fallback=False`: measure the main model) |
| Chats | on disk (`data/chats.sqlite`, 30 days) | in memory, a clean database per question |
| Confirm (any write) | the person clicks | `confirm` column in questions.csv |
| Checks after ⑧ | background checks + thumbs | graded by code (+ judge with `--judge`) |
| Langfuse | one trace per question, env `development` | full runs only: one experiment, env `sdk-experiment` |

---

## 7. MCP: our tools for outside apps, and our agent as a client

[mcp_server.py](src/ams_agent/mcp_server.py) publishes the read tools
over MCP. An outside app's own model picks the tools and writes the
answer, so none of steps ① to ⑧ run: only the tool calls (④h) and
their permission checks.

| | Our app | Through MCP |
|---|---|---|
| Who is asking | sign-in → `context_for` | stdio: `AMS_EMPLOYEE_ID`; HTTP: each request's login token → `context_for` |
| Tools | all 20 | the 12 in `READ_TOOLS` (`get_team`: managers only, `may_use`) |
| Permission check | `permissions.target()` | the same |
| Instructions | `SYSTEM_PROMPT` + asker line | `MCP_INSTRUCTIONS` ([prompts.py](src/ams_agent/prompts.py)) + `asker_facts` |
| Writes (booking, approval, HR cases), preferences | yes | no: writes need our Confirm pause; preferences need our store |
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

## 8. Failure tests

Each way the agent can break, what should happen, and the test that
forces it. `uv run pytest` runs them all ([tests/](tests/)): the models
are scripted fakes and the HR database a fresh copy per test, so no
key, no cost, a few seconds.

| Scenario | What should happen | Tests |
|---|---|---|
| 1. The same call again and again | not run again (earlier result); the 2nd repeat stops the question; reworded searches capped at 3; a failed call is never remembered | [test_loop_fingerprint.py](tests/test_loop_fingerprint.py) |
| 2. A crash halfway through saving | nothing half-saved; told once (no second Confirm); booking again works | [test_failures.py](tests/test_failures.py) |
| 3. A time-out after the write went through | no automatic retry; calling again finds the saved booking or case, with no second Confirm | test_failures.py |
| 4. Hidden instructions in a tool result | an answer that obeys (prompt reference, quoted instructions) is replaced by the safe reply | test_failures.py |
| 5. Two agents passing a request back and forth | not here: needs multi-agent (the year-end review) | – |
| 6. A question with an email and a phone number | the models see placeholders; the person sees the real values | test_failures.py |
| The main model is down | the backup answers | test_failures.py |
| Each budget runs out | model calls, tool calls, tokens, seconds → the fixed reply | test_failures.py |

What these can't show: whether a real model obeys hidden instructions
or loops in the first place. That's the evals' job; these prove the
safety net holds when it does.

## 9. Monitoring

| Part | Status |
|---|---|
| Metrics | done: time, tokens and cost per trace (Langfuse); 9 online checks as 0/1 scores on each app answer, plus thumbs ([quality.py](src/ams_agent/observability/quality.py), [test_monitoring.py](tests/test_monitoring.py)) |
| Trace retention | done: app traces older than `TRACE_KEEP_DAYS` (30) deleted at app start; eval runs kept. Langfuse's own retention setting is Enterprise-only when self-hosted, so this uses its delete API |
| Dashboard | skipped for now: one Langfuse custom dashboard (questions a day, p95 time, cost, each check's rate, thumbs-down rate); free on self-hosted |
| Alerts | skipped for now: Langfuse alerts need a destination (Slack, PagerDuty, GitHub Actions or an https webhook on port 80/443, public address); a local webhook is blocked on purpose. Planned: output check fired (> 0), backup model share > 50% in an hour, daily cost over a limit, p95 over 30 s |
