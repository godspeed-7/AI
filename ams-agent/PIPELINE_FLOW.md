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
 ⓪ Resume            memory.py, app.py     code     a run that stopped half-way finishes first,
        │                                            from its last saved step (also at sign-in)
        │
 ① Request limits    limits.py             code     too long / too fast → refused
        │
 ② Brakes start      middleware/budget.py  code     clock + counters for this question (HR: bigger limits)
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
        │   ├╌╌ summary.py ╌╌╌╌╌╌╌ past 50K tokens, old chat → a summary (a model call);
        │   │                        the kept replies lose their thinking blocks
        │   ├╌╌ prompt (agent.py) ╌╌ fixed instructions (prompts.py) + who's asking (context.py)
        │   │                        + preferences as the chat started (memory.py); same all chat
        │   ├╌╌ router.py ╌╌╌╌╌╌╌ keep only the question's routes' tools (ROUTING on)
        │   ├╌╌ permissions.py ╌╌ hide tools the asker's roles can't use
        │   ├╌╌ todo_list.py ╌╌╌╌ HR only: the to-do list tool + its instructions
        │   ├╌╌ resilience.py ╌╌╌ retry what can pass, then the backup model
        │   └╌╌ prompt cache ╌╌╌╌ tools + prompt re-read at 10% of the price
        │   after each model call:
        │   └╌╌ budget.py ╌╌╌╌╌╌╌ BudgetCount: the call + its tokens counted (runs first,
        │                            so a send-back in ⑤ can't skip it)
        │   each tool call:
        │   ├╌╌ policy.py ╌╌╌╌╌╌╌╌╌╌╌╌╌╌ allow / ask / deny (unknown tool: deny); every call a row
        │   │                              in the audit log (audit.py, append-only)
        │   ├╌╌ loop_fingerprint.py ╌╌╌╌ same tool + inputs as earlier → not run, earlier result
        │   ├╌╌ retry ╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌╌ reads: 1 retry; writes: none (they may have gone through)
        │   ├╌╌ permissions.py ╌╌╌╌╌╌╌╌╌ whose records may be read
        │   ├╌╌ tools/records.py ╌╌╌╌╌╌╌ fixed SQL on hr.sqlite (db.py)
        │   ├╌╌ tools/departments.py ╌╌╌ HR: a whole department's (or "All") leave + claims
        │   ├╌╌ tools/policy_search.py ╌ handbook search (ams-assistant)
        │   ├╌╌ tools/calculator.py ╌╌╌╌ sums, % and day counts in code, inputs from the tools
        │   ├╌╌ tools/helper.py ╌╌╌╌╌╌╌╌ HR: one part of a job, done by a small agent of its own
        │   ├╌╌ tools/leave_booking.py ╌ checks, pause for Confirm / Cancel, save
        │   ├╌╌ tools/approvals.py ╌╌╌╌╌ a manager decides leave: same pause
        │   ├╌╌ tools/hr_cases.py ╌╌╌╌╌╌ a person takes over (HR case): same pause
        │   └╌╌ tools/send_review.py ╌╌╌ HR: each head's review, written by code: same pause → outbox
        │
 ⑤ Number check      number_check.py             code     a number in no tool result → sent back
   + Reviewer        middleware/review.py        1 call   draft missing a fact → sent back
        │   1 send-back in all (HR: 2); numbers still not found → listed under the answer
        │
 ⑥ Output check      middleware/output_check.py  code     quotes the prompt (or its fixed marker) → safe reply
        │
 ⑦ Shown             respond.py, pii.py    code     names next to IDs, real values for placeholders, thumbs
        │
 ⑧ After
            ├╌╌ observability/quality.py ╌╌ background checks + thumbs → quality.sqlite + scores
            └╌╌ observability/tracing.py ╌╌ the whole run as one Langfuse trace, personal values masked
```

Every step is saved as it ends (the checkpointer, `data/chats.sqlite`), so a run
stopped by a restart goes on from there (⓪).

Model calls: ③ always makes one call; ③b one more when ROUTING is on. ④ makes one per round
(usually 2: ask for tools, then answer; 3 with a sum for the calculator). ⑤ makes one per draft,
none when the number check already sent it back. A helper (HR) makes its own. Everything else is code.

---

## 2. Each step

| # | Step | Code or model | What it does | Main settings | If it fails |
|---|---|---|---|---|---|
| – | Sign-in | code ([context.py](src/ams_agent/context.py)) | Looks up the employee, gives roles (employee, manager, hr), fixes one chat ID per person | `HR_DEPARTMENT` | Unknown ID → not signed in |
| ⓪ | Resume | code (`unfinished`, [memory.py](src/ams_agent/memory.py); `finish`, [app.py](app.py)) | At sign-in and before a new question: a run that stopped half-way (the app restarted, or the person asked again while it ran) goes on from its last saved step with no new input; saved steps aren't run again. Each step is saved before the next starts (`durability="sync"`); a tool that ended just before a crash can run again (its save was lost: at-least-once), so every write finds its twin. Not a run waiting for Confirm (that's the Confirm box), nor one that failed (the person saw the error) | – | Fails again → the plain error, and the chat goes on. One server only: a second tab signing in mid-run would finish it twice |
| ① | Request limits | code ([limits.py](src/ams_agent/limits.py)) | Refuses a message that is too long or a person asking too fast | `MAX_MESSAGE_CHARS` 2,000, `MAX_QUESTIONS_PER_MINUTE` 10 | – (app only, not in evals) |
| ② | Brakes | code ([budget.py](src/ams_agent/middleware/budget.py)) | Starts the clock; before every model call checks the budget for this question. Set at about twice the most measured use (49 Phase 1 answers: up to 6 model calls, 7 tool calls, 48K tokens, 23 s). HR gets bigger ones: department-wide work takes more steps | `MAX_MODEL_CALLS` 10, `MAX_TOOL_CALLS` 15, `MAX_SEARCHES` 3 (handbook searches), `MAX_SECONDS` 90, `MAX_TOKENS` 100,000; HR: `HR_MAX_MODEL_CALLS` 40, `HR_MAX_TOOL_CALLS` 50, `HR_MAX_SECONDS` 600, `HR_MAX_TOKENS` 1,000,000 | Over a budget → `STOP_REPLY`, run ends |
| ②b | Personal data | code ([personal_data.py](src/ams_agent/middleware/personal_data.py), [pii.py](src/ams_agent/pii.py)) | Before any model or trace step sees the question: phone numbers, emails, card, bank, PAN, Aadhaar, UAN and SSN numbers → `[PHONE_1]`-style placeholders, for good in the chat; the real values in the chat's vault (state, never in the output). Names and employee IDs stay | `PII_KINDS`, `PII_MIN_SCORE` 0.4, `PII_PHONE_REGIONS` | A format no pattern knows gets through |
| ③ | Topic guard | **1 model call**: GUARD ([topic_guard.py](src/ams_agent/middleware/topic_guard.py)) | Reads the question + recent chat, answers on-topic yes / no against the allow-list (`TOPICS`, [prompts.py](src/ams_agent/prompts.py)) | `GUARD_MESSAGES` 5 | Off-topic → `OFF_TOPIC_REPLY`. Guard fails → backup model; both fail → question goes on (fail open) |
| ③b | Router (**off** by default) | **1 model call**: ROUTER ([router.py](src/ams_agent/middleware/router.py)) | Sorts the question into at most 2 routes (leave, pay, expenses, …); before each model call only those routes' tools + `ALWAYS_TOOLS` are offered. Shown as "🧭 Route" in the app. See section 4 | `ROUTING`, `ROUTES`, `MAX_ROUTES` 2, `ALWAYS_TOOLS` | Unsure, too many routes or the call fails → `general` = every tool (fail open) |
| ④a | Budget check | code ([budget.py](src/ams_agent/middleware/budget.py)) | First, before every model call: the budgets started in ② (model calls, seconds, tokens) | see ② | Over a budget → `STOP_REPLY`, run ends |
| ④a2 | Loop fingerprint | code ([loop_fingerprint.py](src/ams_agent/middleware/loop_fingerprint.py)) | Each read tool call gets a fingerprint: a hash of the tool name + inputs (lower case, no punctuation, words sorted). The same fingerprint already settled in this question → not run; the model gets the earlier result + "answer or change the inputs". Worked out from this question's messages: errors are never kept (a database that was down may be up), a write clears the list. Shown as "🔁 Loop fingerprint" | `MAX_REPEATS` 2 | 2 repeats → `STOP_REPLY` (reason `repeated_calls`), run ends |
| ④b | Shorten long chat | model call, long chats only: SUMMARY ([summary.py](src/ams_agent/middleware/summary.py)) | Old part of the chat → a summary; the kept replies lose their thinking blocks (Claude seals each to the chat before it, so after a summary it refuses them). Only near the model's limit: lower, it summarised in the middle of HR's work (Anthropic's own compaction: 150K default, 50K at least) | `SUMMARY_AT_TOKENS` 50,000, `SUMMARY_KEEP_MESSAGES` 20 | – |
| ④c | Prompt | code (`with_asker`, [agent.py](src/ams_agent/agent.py)) | Builds the prompt before each model call: `SYSTEM_PROMPT` (fixed, [prompts.py](src/ams_agent/prompts.py); its placeholder line is always there) + the asker line (`about_asker`, [context.py](src/ams_agent/context.py), from the sign-in details) + the preferences as they were when the chat started (`ChatPreferences`, [memory.py](src/ams_agent/memory.py), kept with the chat). Claude ties a chat's earlier thinking to the exact prompt, so it stays the same all chat; a preference saved mid-chat works through the tool's reply, and is in the prompt from the next chat | – | A prompt that changed mid-chat → Claude refuses the next call (400) and the backup answers the rest of that chat |
| ④d | Tools by role | code (`offer_by_role`, [permissions.py](src/ams_agent/permissions.py)) | Hides tools the asker's roles can't use (`get_team`, leave approval: managers; the case queue, department tools, helper, to-do list: hr) | `TOOL_ROLES` | – |
| ④d2 | To-do list (HR) | code ([todo_list.py](src/ams_agent/middleware/todo_list.py), LangChain's `TodoListMiddleware`) | For HR only: adds the `write_todos` tool and its instructions (about 1,300 tokens), so a department-wide job can be planned and ticked off; the list is saved with the chat ("todos"). Other people's prompts don't change | `TOOL_ROLES` | Someone else calls it → refused; two calls in one turn → refused |
| ④e | Recovery | code ([resilience.py](src/ams_agent/middleware/resilience.py)) | Retries errors that can pass, then switches to the backup model; breaker skips a model that keeps failing | `AGENT.retries` 2, `BREAKER_FAILURES` 3, `BREAKER_SECONDS` 600 | Both models fail → plain error message |
| ④f | Prompt cache | code (LangChain middleware) | Marks tools, prompt and chat so far, so the next call reads them at 10% of the price | `PROMPT_CACHE_TTL` 5m | Backup (not Claude): no caching |
| ④g | **Agent model** | **model calls**: AGENT | Picks tools, reads their results, writes the answer | `AGENT`: Haiku 5.5, adaptive thinking, 60 s, `max_output` 16,000 | See ④e |
| ④g2 | Counting | code (`BudgetCount`, [budget.py](src/ams_agent/middleware/budget.py)) | After each model call: counts the call and its tokens for ②. Last in the middleware list, because after-model hooks run in reverse and a send-back (⑤) skips the ones after it | – | – |
| ④h0 | Policy + audit log | code ([policy.py](src/ams_agent/policy.py), [audit.py](src/ams_agent/audit.py)) | First, on every tool call: one table gives each tool a level: allow (reads, calculator, helper, to-do list, preferences), ask (every write: it pauses for Confirm itself, after its checks) or deny (an unknown tool, or not for the asker's roles). Each call → a row in the audit log: who, roles, tool, inputs (personal values masked), decision, outcome. Triggers refuse any change or delete. The helper's calls too | `LEVELS`, `AUDIT_DB_PATH` (`data/audit.sqlite`) | Deny → "not allowed", never run. The log can't be written → the call fails (not hidden). Calls through the MCP server aren't logged |
| ④h | Tool call | code ([tools/](src/ams_agent/tools/)) | Permission check first (`permissions.target()`), then fixed SQL, the handbook search, the calculator, a helper or the booking. The calculator refuses a number found in no tool result (no new numbers through it). A helper is a small agent made per call: the brief, the asker's read tools (narrowed if asked, never widened), its own limits, no writes; only its short reply comes back | `TOOL_RETRIES` 1 (reads only), `SEARCH_TIMEOUT` 30 s; helper: `HELPER_MAX_MODEL_CALLS` 10, `HELPER_MAX_TOOL_CALLS` 20, `HELPER_MAX_CHARS` 2,000 | A read keeps failing, or the search times out → an error result the model reads ("unavailable right now"). A write fails → no retry; "it may or may not have been saved; calling again is safe" (each write finds its own twin: booking, decision, case) |
| ④i | Confirm pause | code ([leave_booking.py](src/ams_agent/tools/leave_booking.py), [approvals.py](src/ams_agent/tools/approvals.py), [hr_cases.py](src/ams_agent/tools/hr_cases.py), [send_review.py](src/ams_agent/tools/send_review.py)) | Every write checks first, then pauses: the app shows the exact action with Confirm / Cancel; saves only after a yes. HR's send: code writes each head's message from the department tools; HR sees every recipient and message; one transaction into the outbox, once a year per head (a UNIQUE key) | – | Cancel → nothing saved. A crash after a send: resumed, it finds the messages already sent and sends nothing twice |
| ⑤ | Number check + reviewer | code first ([number_check.py](src/ams_agent/number_check.py)), then **1 model call per draft**: REVIEWER ([review.py](src/ams_agent/middleware/review.py)) | Code: every number in the draft must be in a tool result, the question, the asker's details or today's date; the calculator's worked sums count, its refused ones don't; a helper's reply is a claim, only its lookups count. Then the reviewer sees the question, tool results (up to 8,000 characters each) and draft (not the agent's reasoning), writes its notes, then approves or sends them back | `REVIEW_ROUNDS` 1, `HR_REVIEW_ROUNDS` 2 (send-backs by both together), `REVIEW_EARLIER_TURNS` 2 | Numbers still not found at the limit → listed under the answer ("check before using"). Reviewer fails → draft goes out (fail open). Backup answers: number-checked, not reviewed |
| ⑥ | Output check | code ([output_check.py](src/ams_agent/middleware/output_check.py)) | Answer holding the hidden marker or 8 words in a row from the prompt → replaced. The marker (`CANARY`) is fixed: one new at each start changed the prompt, so every saved chat failed after a restart | `LEAK_WORDS` 8 | Leak → `SAFE_REPLY` |
| ⑦ | Shown | code ([respond.py](src/ams_agent/respond.py), [pii.py](src/ams_agent/pii.py)) | Puts names next to employee IDs and the real values back for placeholders (`restore`, with the chat's vault); turns errors into plain messages | – | – |
| ⑧ | After the answer | code ([quality.py](src/ams_agent/observability/quality.py), [tracing.py](src/ams_agent/observability/tracing.py)) | 9 background checks (incl. `repeated_call`, `cancelled` at Confirm) + thumbs → `data/quality.sqlite` and Langfuse scores; the whole run is one trace, every step masked (`pii.mask_trace`: values → `[PHONE]`, vault → `[hidden]`); app traces older than 30 days deleted at app start (`delete_old_traces`; eval runs kept) | `TRACE_APP`, `QUALITY_KEEP_DAYS` 30, `TRACE_KEEP_DAYS` 30 | Langfuse down → not traced, never an error |

---

## 3. The tools (26)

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
| `get_department_leave` | One department's leave, or "All" (the whole company): days lost on 31 December, carried over, settled on leaving, pending requests; totals, the head, capped lists | employees, leave_balances, leave_requests | **hr only** | no |
| `get_department_claims` | One department's (or "All") claims breaking the Finance Handbook's number rules, with the section, and unpaid claims | expense_claims, employees | **hr only** | no |
| `calculate` | Works out sums, differences, % and day counts (`days(2026-11-16, 2027-01-02)`) in code; a number found in no tool result is refused | – | everyone | no |
| `helper` | One part of a bigger job, done by a small agent from a brief, in a fresh context; returns its short reply | the asker's read tools | **hr only** | no |
| `write_todos` | HR's to-do list for department-wide work (from `HrTodoList`, [todo_list.py](src/ams_agent/middleware/todo_list.py), not tools/) | – | **hr only** | yes: the chat's state |
| `get_requests_to_approve` | Pending leave waiting for the manager | leave_requests | **managers only** | no |
| `decide_leave_requests` | Approves / rejects them after Confirm (days: pending → used, or freed) | leave_requests, leave_balances | **managers only**, their reports' requests only | **yes**: leave_requests, leave_balances |
| `hand_to_hr` | Opens an HR case after Confirm (a person takes over) | hr_cases | everyone | **yes**: hr_cases |
| `get_open_cases` | Open HR cases, oldest first (typed values hidden again) | hr_cases | **hr only** | no |
| `close_hr_case` | Closes a case with a resolution after Confirm | hr_cases | **hr only**, never their own case | **yes**: hr_cases |
| `send_department_review` | Sends each department head (or "All" six) their year-end review after Confirm; the message is written by code from the department tools; once a year per head | outbox (+ the department tools' tables) | **hr only** | **yes**: outbox (no email leaves) |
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
offered on average instead of the 20 there were then (after two map fixes: ODC access needs
`get_tickets`; a colleague question can need `get_team`).

---

## 5. Models and calls per question

| Job | Model | Thinking | When | Calls per question* | Cost per question* |
|---|---|---|---|---|---|
| guard | Haiku 5.5 | off | every question | 1 | $0.0001 |
| agent | Haiku 5.5 | adaptive | every round of the loop | ~2.2 | $0.0006 |
| reviewer | Haiku 5.5 | off | each draft answer | ~0.8 | $0.0003 |
| summary | Haiku 5.5 | adaptive | long chats only (app), past 50K tokens | rare | – |
| helper | Haiku 5.5 | adaptive | HR, when the agent hands a part off | 0 normally | – |
| backup | Gemini 3.5 Flash-Lite | default | a failing guard or agent call (app) | 0 normally | free tier |
| judge | Gemma 4 | – | evals with `--judge` only | – | free |

\* From the end-of-Phase-2 full run (`run-20261212-143549.json`, 49
questions): about 4 model calls and **$0.0010** per question; $0.047
for the run (Phase 1's: $0.050), so $0.0011 per right answer (43).

HR's year-end review (all six departments, every model call counted,
3 runs each): as one agent **$0.0035** per right review, 19 s; with one
helper per department $0.0097, 43 s, both 3 of 3 right. One agent is
the default: the department tools already return small totals.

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
| Resume ⓪ | yes | no: each question runs to the end |
| Audit log | `data/audit.sqlite` | the same file, unless `AUDIT_DB_PATH` is pointed elsewhere |

---

## 7. MCP: our tools for outside apps, and our agent as a client

[mcp_server.py](src/ams_agent/mcp_server.py) publishes the read tools
over MCP. An outside app's own model picks the tools and writes the
answer, so none of steps ① to ⑧ run: only the tool calls (④h) and
their permission checks.

| | Our app | Through MCP |
|---|---|---|
| Who is asking | sign-in → `context_for` | stdio: `AMS_EMPLOYEE_ID`; HTTP: each request's login token → `context_for` |
| Tools | all 26 | the 12 in `READ_TOOLS` (`get_team`: managers only, `may_use`); not the department tools, calculator, helper or send |
| Permission check | `permissions.target()` | the same |
| Instructions | `SYSTEM_PROMPT` + asker line | `MCP_INSTRUCTIONS` ([prompts.py](src/ams_agent/prompts.py)) + `asker_facts` |
| Writes (booking, approval, HR cases), preferences | yes | no: writes need our Confirm pause; preferences need our store |
| Guard, reviewer, output check, tracing | yes | no: the outside app answers |
| Policy + audit log (④h0) | yes | no: calls through the server aren't logged |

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
token. Booking, preferences, the department tools, the calculator, the
helper and the send stay imported. It's off because, for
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
| Each budget runs out | model calls, tool calls, tokens, seconds → the fixed reply; a call the reviewer sent back still counts | test_failures.py |
| HR's department-wide work | HR gets bigger limits and the to-do list; others get neither | [test_hr_work.py](tests/test_hr_work.py) |
| A number from nowhere in an answer | sent back (1 round; HR 2), then listed under the answer; a helper's reply is a claim, its lookups the evidence | [test_review.py](tests/test_review.py) |
| Arithmetic | sums, % and day counts worked out in code; anything else (`__import__`, `**`, functions) refused; a number in no tool result refused, and a refused sum is no evidence | [test_calculator.py](tests/test_calculator.py) |
| Department totals | match a hand count; each broken rule found with its section; lists capped; answers stay small; HR only | [test_departments.py](tests/test_departments.py) |
| A helper | starts fresh; tools narrowed, never widened; stops at its own budget; long reply cut; HR only | [test_helper.py](tests/test_helper.py) |
| A long chat is summarised | the kept replies lose their thinking (Claude refuses them otherwise) | [test_summary.py](tests/test_summary.py) |
| A tool call outside the policy | every tool has a level; unknown or not for your roles → denied, never run, logged; allowed calls logged with their inputs; the log can't be changed | [test_policy.py](tests/test_policy.py) |
| Sending the year-end review | the message is written by code; HR sees every message, then it's sent once; asking again sends nothing; Cancel sends nothing; "All" reaches every head | test_policy.py |
| A run stops half-way (crash, restart) | it finishes from its last saved step, saved steps aren't run again; a stop before the tools ran doesn't break the chat; a crash right after a send sends nothing twice; a run waiting for Confirm or one that failed isn't resumed | [test_resume.py](tests/test_resume.py) |
| A phone number or a preference mid-chat | the agent's system prompt stays the same for the whole chat; a saved preference is in the next chat's prompt | [test_prompt_fixed.py](tests/test_prompt_fixed.py) |

What these can't show: whether a real model obeys hidden instructions
or loops in the first place. That's the evals' job; these prove the
safety net holds when it does.

## 9. Monitoring

| Part | Status |
|---|---|
| Metrics | done: time, tokens and cost per trace (Langfuse); 9 online checks as 0/1 scores on each app answer, plus thumbs ([quality.py](src/ams_agent/observability/quality.py), [test_monitoring.py](tests/test_monitoring.py)) |
| Audit log | done: every tool call, who, inputs (masked), decision and outcome, in `data/audit.sqlite`; append-only (triggers). Production: a write-once store |
| Trace retention | done: app traces older than `TRACE_KEEP_DAYS` (30) deleted at app start; eval runs kept. Langfuse's own retention setting is Enterprise-only when self-hosted, so this uses its delete API |
| Dashboard | skipped for now: one Langfuse custom dashboard (questions a day, p95 time, cost, each check's rate, thumbs-down rate); free on self-hosted |
| Alerts | skipped for now: Langfuse alerts need a destination (Slack, PagerDuty, GitHub Actions or an https webhook on port 80/443, public address); a local webhook is blocked on purpose. Planned: output check fired (> 0), backup model share > 50% in an hour, daily cost over a limit, p95 over 30 s |
