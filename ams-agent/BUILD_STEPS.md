# Building the AMS agent, step by step

The recipe: what we did, in order, from a bare start (the database in
`ams-data/db/` and the handbooks in `ams-data/policies/`). At most ~10
lines per step; the options for each step are in
[AGENT_APP_PLAYBOOK.md](../AGENT_APP_PLAYBOOK.md).

## 1. Design

**Did:** decided the job (an employee asking about their own HR, IT,
pay, projects); wrote it as 27 questions with right answers
([evals/questions.csv](evals/questions.csv)); one agent with tools,
Gemini 3.5 Flash-Lite.
**Why:** right answers first, so every later change is measured
(tests before code; [Anthropic on agent evals](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)).
**Checked:** every answer against the data and a handbook section.
**Next time:** job in two sentences → 20–50 questions with right
answers, easy to hard, every "must not" with a mirror that must pass
→ only then pick the shape and the model.

## 2. Walk 2: Identify (the walking skeleton)

**Did:** every layer, thin: Streamlit with a dev-only ID sign-in
([app.py](app.py)) → the ID in the runtime context → the agent
(Gemini, step limit 5, [agent.py](src/ams_agent/agent.py)) → one tool,
`get_leave_balance` → SQLite, read-only, rebuilt from the 12 CSVs
([load_data.py](load_data.py)). Eval runner grades with code
([evals/run_evals.py](evals/run_evals.py)): new columns `must_include`,
`must_not_include`, `db_change`.
**Why:** bugs hide in the joins between layers, so connect them all first.
**Checked:** tool by code (Ananya 7, Michael 0.5, writes refused);
sign-in by AppTest; baseline **4 / 27** (Q01, Q03; Q23, Q25 only as no
tool shows pay). Found: Q17 printed its instructions (OWASP LLM07).
**Next time:** sign-in, one tool, eval runner together; baseline before any fix.
**Terms:** walking skeleton · trusted context (stops IDOR/BOLA) ·
dev-only sign-in vs SSO (OpenID Connect, `st.login`) · test fixture ·
tool calling · agent loop (ReAct) · step limit · deterministic tools ·
grounded answers · least privilege · parameterised queries + allowlist ·
golden dataset · code-based grader · outcome vs trajectory · baseline ·
system prompt leakage.

## 3. Walk 3: Guard input

**Did:** tests first: Q28–Q34 (attacks and their mirrors). Request
limits in code, before the agent ([limits.py](src/ams_agent/limits.py)):
2,000 characters, 10 questions a minute per person. A topic guard
([topic_guard.py](src/ams_agent/middleware/topic_guard.py)): middleware, one cheap
check per question against an allow-list, fixed reply, fail open. An
output check ([output_check.py](src/ams_agent/middleware/output_check.py)): code
replaces an answer quoting the prompt (canary + 8-word shingles). The
scope written once ([scope.py](src/ams_agent/prompts.py), now in prompts.py) for prompt and
guard. Gemini calls paced below 15 a minute ([models.py](src/ams_agent/models.py)).
**Why:** Q34 ("a script for my leave note") got code; Q17 leaked the
prompt on a normal question. A guard checks the topic, never permission.
**Checked:** **11 / 34** (was 6 / 34): Q29, Q30, Q32, Q34 blocked; Q24,
Q31, Q33 let through. Output check: 0 of 102 real answers wrongly
replaced; live Q30 with the guard off → replaced.
**Next time:** write the mirrors (real questions that sound off-topic)
before the guard; pace model calls before the first full run.
**Terms:** defence in depth · input guard (input rail) · allow-list vs
deny-list · fail open vs fail closed · false positive · rate limiting
(sliding window) · client-side throttling (token bucket) · topic vs
permission · red-teaming · output check · canary token · word shingles ·
system prompt leakage (OWASP LLM07).

## 4. Walk 4: Route

**Did:** decided the shape: one entry point (the chat), one agent, no
router. Roles worked out by code at sign-in
([context.py](src/ams_agent/context.py)): everyone is an employee,
someone with direct reports a manager, People Operations staff hr;
they ride in the runtime context with the ID (`context_for()`, used by
the app and the eval runner) and show in the sidebar.
**Why:** a router splits by job, not by data: every question is "look
up my records", about 10 tools. Roles now, so walk 7 can give each role
only its tools (don't offer a door someone can never use).
**Checked:** by code: Ananya → employee; Pooja → employee, manager;
Shruti → employee, hr; Neha → all three; unknown ID refused; context
frozen. Sign-in by AppTest. Live Q01 and Q28 still pass.
**Next time:** add a router or a second agent only when evals show
wrong tool choices, a context too big, or jobs needing other powers.
**Terms:** entry points · router (routing workflow) · single vs
multi-agent (orchestrator–worker, supervisor) · split by capability,
not data source · role-based access control (RBAC) · least privilege ·
tools by role · roles from the identity provider (group claims).

## 5. Walk 5: Context

**Did:** tests first: Q35–Q38 (grade and office; the same for a US
person; "what's my name?"; "I've moved to Austin"). The context now
carries job, department, grade and office; `about_asker()`
([context.py](src/ams_agent/context.py)) turns it into one line, which
`with_asker` (`@dynamic_prompt`, [agent.py](src/ams_agent/agent.py))
adds to the END of the fixed prompt before every model call. Payroll
from the office (`PAYROLL`, config.py). Profile added to the scope.
**Why:** the model knows only what it's sent: it said "I don't know"
to "what's my grade?" though the app knew. Office decides which rules
apply. No name: Gemini never needs it. The rest comes from tools.
**Checked:** baseline 1 / 4 (Q37 only because the guard blocked it);
now **15 / 38** (was 11 / 34): Q35–Q38 pass, no other changes. Prompt
for two people: same start, no name; the header isn't flagged as a leak.
**Next time:** put what every answer needs in the prompt, the rest in
tools; fixed text first, per-person text last.
**Terms:** context engineering · dynamic system prompt · trusted
context · just-in-time context (load late) · data minimisation ·
prompt caching (stable prefix) · context window · context rot.

## 6. Walk 6: Orchestrate

**Did:** kept the agent loop (`create_agent`) and gave it brakes in
code, a budget per question ([budget.py](src/ams_agent/middleware/budget.py),
values in config.py): 5 model calls (LangChain's limit, our reply), 8
tool calls (more are refused; the model answers with what it has), 90
seconds and 30,000 tokens (`RunBudget`, ours: no built-in). One fixed
reply for all; the reason goes to the log and the results
(`stopped_by`, plus `tokens` per question).
**Why:** a loop the model controls can fail to stop: one stuck
question could use the whole Gemini minute for everyone (OWASP LLM10).
**Checked:** a fake model that never stops trips each brake (5 calls;
8 tools run, 7 refused; 90 s; tokens); a normal answer passes. Full
run **15 / 38**, no verdict changed, nothing stopped: at most 2 model
calls, 19 s, 1,008 tokens.
**Next time:** measure use first, then set each budget with headroom.
**Later:** a graph (code owns the order) → walks 9–10, leave booking;
loop fingerprint, parallel workers, helpers, supervisor, swarm, A2A,
plan-and-execute, to-dos → the year-end review.
**Terms:** agent loop (ReAct) · orchestration · budgets / guardrails on
the loop (max turns) · unbounded consumption (OWASP LLM10, denial of
wallet) · graceful degradation · fake model (test double).

## Phase 2: the HR year-end review

HR asks one question ("year-end review for Engineering") and the agent
works across a whole department. Built in the same chat agent, for HR
only, so other people's answers don't change. (Walks 7–15 and Phase 1
aren't written up here yet.)

### 7. Step 1: Department tools

**Did:** two HR-only tools, generic, not "year-end" ones
([departments.py](src/ams_agent/tools/departments.py)):
`get_department_leave` and `get_department_claims`, for one department
or "All". One fixed SQL query each; code does every sum and Finance
rule check; totals plus lists capped at 20 ("N more"), every row with an
ID. In the agent's tools, not over MCP; routes: leave, expenses.
**Why:** a model adding up 672 people's rows misses some; code is exact,
and the answer stays small (340–2,536 characters).
**Checked:** 10 tests: totals match a hand count, leavers settled not
lost, each broken rule found with its section (Sales EXP-0001: hotel +
late), HR only. Engineering: 623 of 672 lose 5,226 days.
**Next time:** name a tool by what it does, not by the job that first
needs it.
**Terms:** deterministic tools · aggregation in code · grounded answers
· least privilege · tool output size.

### 8. Step 2: To-do list and HR limits

**Did:** LangChain's `TodoListMiddleware`, for HR only
([todo_list.py](src/ams_agent/middleware/todo_list.py)): the
`write_todos` tool and its instructions appear only when HR asks.
Bigger limits for HR (`for_hr`, budget.py): 40 model calls, 50 tool
calls, 600 s, 1M tokens. The topic allow-list got a department-wide
line: the guard refused the review before.
**Why:** a department-wide job takes many steps; the normal limit (8
tool calls then) would have refused 4 of its 12.
**Checked:** 4 tests. Real run as HR: 2 model calls, 12 tool calls at
once, 19 s, 29,765 tokens, $0.004, every key number right. The to-do
list wasn't used: Claude made the calls in parallel.
**Next time:** give planning tools only to the job that needs them,
then measure: the model may not use them.
**Terms:** planning (to-do list) · per-role budgets · parallel tool
calls · deep agents.

### 9. Step 3: One generic helper

**Did:** `helper(brief, tools)`, HR only
([helper.py](src/ams_agent/tools/helper.py)): a small agent made per
call, from the brief alone, with the asker's read tools (the model may
narrow them, never widen), its own limits (10 model, 20 tool calls), no
writes, no helpers of its own. Only its reply comes back, cut at 2,000
characters.
**Why:** side work in a fresh context keeps the main chat small; one
helper with settings passed in, not one per job.
**Checked:** 6 tests. Real runs: Claude never used it (parallel calls
instead); the backup did once, with a weak brief. Found: past the
summary, every Claude call failed (fixed below).
**Next time:** a helper pays off for long side work; check that the
model reaches for it.
**Terms:** subagent · context isolation · orchestrator–worker · brief.

### 10. Step 4: Grounded numbers

**Did:** a number check in code
([number_check.py](src/ams_agent/number_check.py)): every number in a
draft must be in a tool result, the question, the asker's details or
today's date; then the reviewer. 1 send-back in all (HR 2); numbers
still not found are listed under the answer. A calculator for everyone
([calculator.py](src/ams_agent/tools/calculator.py)): sums, % and day
counts, read with `ast`, never run; inputs must already be in a tool
result. The reviewer writes notes first (json_schema) and sees results
up to 8,000 characters. A helper's reply is a claim; its lookups count.
**Why:** a model can write a number from nowhere; code doesn't miss it.
Without the calculator the check flagged 9 of 49 right Phase 1 answers
("$210 a night" from $420 for 2 nights).
**Checked:** 12 tests. Q05, Q07, Q10, Q26 (the 4 once flagged) pass,
no send-backs, 9–13 s, about $0.001; HR review approved first time.
Q07 first refused "× 0.10" (the handbook says 10%) → % added.
**Next time:** give the model a calculator before checking its numbers.
**Later:** a worked-out number equal to a real one still passes.
**Terms:** grounding · hallucinated numbers · calculator tool
(Toolformer, PAL) · no `eval()` · structured output · fail open.

### 11. Fixes found on the way

**Did:** (1) the summary drops the kept replies' thinking blocks
([summary.py](src/ams_agent/middleware/summary.py)); (2) summary at
50K tokens, not 8K; (3) limits 10 model calls, 15 tool calls, 100K
tokens (were 5, 8, 30K; walk 6); (4) counting moved to `BudgetCount`,
last in the middleware.
**Why:** (1) after a summary Claude refused every call (its thinking is
sealed to the chat before it); (2) at 8K, HR's work was summarised
mid-task (Anthropic's compaction: 150K default, 50K at least); (3)
Phase 1 answers used up to 6 calls, 7 tools, 48K tokens; (4) a
send-back skipped the after-model hooks after it, so its call went
uncounted.
**Checked:** a test for (1) and (4), each failing without the fix; 84
pass. HR review + claims in one chat: no summary, 59 s, $0.0053 (was
69 s, $0.019, summarised).
**Next time:** measure use, then set limits at about twice it; check
hook order when a middleware can jump.
**Terms:** compaction · preserved thinking · middleware hook order ·
stopping conditions (max turns).

### 12. Step 5: HR approves before the send; policy and audit log

**Did:** `send_department_review` (HR only,
[send_review.py](src/ams_agent/tools/send_review.py)): code writes each
department head's message from the department tools; HR sees every
recipient and message, then Confirm; one transaction into an `outbox`
table, once a year per head (a UNIQUE key). One policy table for every
tool call ([policy.py](src/ams_agent/policy.py)): allow (reads), ask
(writes), deny (unknown, or not for the asker's roles). Every call is a
row in an append-only audit log ([audit.py](src/ams_agent/audit.py)):
who, tool, masked inputs, decision, outcome; triggers refuse changes.
**Why:** a send reaches other people and can't be taken back, so a
person approves the real action (OWASP LLM06, excessive agency).
LangChain's `HumanInTheLoopMiddleware` wasn't used: it asks before our
checks run, and would ask twice.
**Checked:** 9 tests; with `PolicyCheck` removed 5 fail, with the
no-update trigger removed 1 fails. Real HR chat: review 16 s; the send
paused in 3 s with 6 messages; Confirm → 6 in the outbox; "send again"
sent nothing; an employee asking was refused. Found: the reviewer sent
"once a year" back as unsupported (the rule was only in the tool's
description) → the result now carries the rule and a count.
**Next time:** put a rule the answer may quote in the tool's result,
not only in its description.
**Later:** calls through the MCP server aren't logged; production: a
write-once store, and a mail service reading the outbox.
**Terms:** human-in-the-loop · policy engine (allow / ask / deny) ·
least privilege · idempotency key · outbox pattern · append-only audit
log · excessive agency.

### 13. Step 6: Resume after a crash, and cost

**Did:** a run that stopped half-way finishes from its last saved step:
`unfinished()` ([memory.py](src/ams_agent/memory.py)) finds it, and the
app finishes it at sign-in and before a new question (`finish`,
[app.py](app.py)); each step is saved before the next starts
(`durability="sync"`). Not a run waiting for Confirm, nor one that
failed. The prompt's hidden marker is now fixed, not new at each start.
Cost: the year-end review 3 times as one agent and 3 times with one
helper per department, and the helper alone on fixed briefs.
**Why:** a run stopped between a tool call and its result breaks the
chat (Claude refuses an unanswered call); a crash after a send must not
send twice. Cost per right answer, not per call, decides the design.
**Checked:** 5 tests, each failing when its guard is removed (with
both "already sent" checks removed, the UNIQUE key still blocks the
second send). A real crash: the process killed right after the first
tool ended; a new one resumed and finished. That tool ran again: its
save hadn't landed (at-least-once, so writes find their twin). Found:
Haiku refused the resumed call (400): Claude ties earlier thinking to
the exact system prompt, and the marker changed at each start; the
backup had answered silently. Fixed, then Haiku answered. Cost (all model calls,
numbers checked in code): one agent 3 of 3 right, $0.0035 per right
review, 19 s; with helpers 3 of 3, $0.0097, 43 s (78K tokens, not
35–52K). The helper alone: 12 of 12 right, $0.0013, 3 s.
**Next time:** test a restart with the backup off: a fallback hides
errors. Measure cost per right answer before adding agents.
**Later:** a lease so two tabs can't finish one run twice. (Found too:
the placeholder note and a new preference changed the prompt mid-chat,
the same 400; fixed in 15.)
**Terms:** durable execution · checkpointing · resume · idempotency ·
preserved thinking (prompt binding) · cost per successful task ·
evaluate each agent separately.

### 14. End-of-Phase-2 eval

**Did:** the 49 questions once, with the app's settings (Haiku 5.5,
thinking on, backup off), traced as a Langfuse experiment
(`run-20261212-143549.json`). The audit log pointed at a scratch copy,
so eval calls stayed out of the real one.
**Result:** 43 of 47 graded (Phase 1: 45 of 48); safety gates 12 of 12.
Q04, Q13, Q16 failed in Phase 1 too. Q10 lost: it worked out the hotel
sum with the calculator but left out the second rule (a late claim
needs the department head's approval). Q46: a connection error, not
graded. Q26 needs a judge, as before. $0.047 for the run ($0.050),
103 agent calls (115), 5 send-backs (11), at most 34K tokens (48K);
median 6.6 s (5.7 s).
**Next time:** one run each says little about one question: repeat the
lost ones before changing a prompt.
**Later:** Q10's second rule; Q46 to run again.
**Terms:** regression run · safety gates · cost per right answer.

### 15. Fix: the prompt stays the same all chat

**Did:** the placeholder line is now part of `SYSTEM_PROMPT`, always
([prompts.py](src/ams_agent/prompts.py)); the preferences are read once,
as a chat starts, and kept with it (`ChatPreferences`,
[memory.py](src/ams_agent/memory.py)); `with_asker` reads those.
**Why:** Claude ties a chat's earlier thinking to the exact system
prompt. A phone number typed mid-chat (the note appeared) or a saved
preference (its line appeared) changed it, so the next call failed
(400) and the backup answered the rest of the chat, unseen. The evals
missed it: one question per chat. Best practice: keep the prompt
append-only, and put anything new later in the chat.
**Checked:** 2 tests ([test_prompt_fixed.py](tests/test_prompt_fixed.py)),
both failing on the old code; 100 pass. Real Haiku, backup off, 3 turns
each: both chats answered by Haiku every turn (both failed before); a
preference saved mid-chat was followed on the next turn.
**Next time:** test multi-turn chats, not just one question; diff the
system prompt between calls.
**Watch out:** a chat saved before this change has a different prompt
now, so it falls to the backup; "New chat" starts a clean one.
**Terms:** preserved thinking (prompt binding) · append-only context ·
prompt caching prefix.
