# brief-crew-diagrid: design

The same job as `brief-graph-diagrid`, run by a CrewAI crew and made durable by Diagrid Catalyst
through Diagrid's CrewAI integration (`diagrid[crewai]`, `DaprWorkflowAgentRunner`). It is a crash
recovery test harness: each step leaves evidence, so a step that runs twice after a pod restart shows.

## What Diagrid's CrewAI runner does (diagrid 0.5.5)

`DaprWorkflowAgentRunner(agent, name)` registers one workflow, `agent_workflow`. It loops two
activities, scheduled by name:

- `call_llm_activity`: `litellm.completion(model, messages, tools)`, with no headers and no `api_base`.
- `execute_tool_activity`: looks the tool up by name in a global registry and calls `tool._run(**args)`.

The workflow input carries `agent_config`, `task_config`, `messages` and `session_id`. The tool
activity receives `session_id`. The LLM activity receives nothing that identifies the run.

## The problems, and the decisions

### 1. Traceparent on every LLM call, wherever the activity runs

Diagrid's LLM activity cannot send headers, and it cannot reach the injected `OPENAI_BASE_URL`
either. We do not edit the library. Instead:

- **We register our own two activities under the library's names.** Our `BriefCrewRunner`
  subclasses `DaprWorkflowAgentRunner` and overrides `_register_workflow_components`. It registers
  Diagrid's own `agent_workflow`, plus our `call_llm_activity` and `execute_tool_activity`. Dapr
  resolves an activity by the name it was registered under. Failing that, it uses the function's
  `__name__`. The library's functions are never registered, so the workflow's
  `ctx.call_activity(call_llm_activity, …)` resolves to ours. The library is not edited.
- **The request's data travels by run id, not in memory.** Before a run starts, `job.py` writes a
  *turn record* `turn/<run_id>` to the platform's agent-state store. It holds the job id, the part,
  the traceparent, the model and the date. The run id *is* the workflow instance id. Every activity
  reads `ctx.workflow_id`, loads the record and builds its own LLM, gateway and store clients from the
  platform's environment. The record lives outside the pod, so an activity that Catalyst runs on the
  replacement pod carries the original traceparent. It never relies on a contextvar from the old
  process.
- Our LLM activity (`conductor.py`) calls the router through the OpenAI client with
  `extra_headers={"traceparent": …}` inside `bound_traceparent`, which is the same pattern as
  `tool_loop.py`. If there is no traceparent, it raises and nothing is sent.
- Our tool activity is Diagrid's own `execute_tool_activity`, unchanged, wrapped. Around that one
  synchronous call, a contextvar holds the activity id (`run#task`), so the CrewAI tool knows which
  run and which activity it is in. The step itself then loads the turn record by run id, as above.
- Every step that calls the LLM or MCP (plan, search, shortlist, read, write, graph, save) runs
  brief-graph's unchanged bodies. They use `tool_loop` for the LLM and `Toolbox` for MCP, and both
  carry the traceparent.

### 2. Deterministic steps, so the ledger means something

If the model is free to pick tools, the order is not fixed, and a repeat by the model would look
like a durability bug. The simplest design that keeps "a re-executed finished step is charged twice
and visible" is this:

- **Each CrewAI tool is one step**, seven tools for seven steps: `plan_search`, `search_web`,
  `shortlist_sources`, `read_source`, `write_brief`, `add_to_graph` and `save_brief`. Each step is
  charged 2 credits once its work is done, with the same 14-credit ledger and the same fixed calls as
  brief-graph. The LLM steps (plan, shortlist, write) make their own single fenced model call inside
  the tool.
- **Two crew runs per job**: part one (plan, search, shortlist), then the human's choice as A2A
  `input-required` with structured options, then part two (read, write, graph, save). One CrewAI
  Agent holds all seven tools, so one runner serves both parts. Each run's workflow input offers the
  conductor only its part's tools. The last tool of each part has `result_as_answer`, so the run ends
  straight after it.
- **The tools take no arguments.** A step's inputs and outputs live in the job's *work record*
  (`work/<job>` in the platform store), not in tool arguments. The model cannot change what a step
  works on, and its tools return only "X is done, call Y next". The conductor never sees the user's
  text or any web content, which removes the prompt-injection path through the conductor.
- **Each conductor turn calls exactly one tool.** Our LLM activity sends `tool_choice="required"`
  and `parallel_tool_calls=False`. Once a step has stopped the job, it offers no tools, so the next
  turn is the final answer and the workflow ends.
- **Order and repeats are enforced by the step, not trusted to the model:**
  - Out of order (its input is missing from the work record): refused, nothing runs, not charged.
    The model is told which tool to call first.
  - Already finished by a **different** activity, meaning the model called the step a second time:
    refused, not charged.
  - The **same** activity (`run#task`) running again: allowed and charged again. This is Catalyst
    re-executing an activity whose completion was lost, which is exactly the repeat the ledger
    exists to show. Task ids come from the workflow's deterministic replay, so a re-execution always
    has the same id, and a new model call always has a new one.
- **Conductor turns are not charged, but they are recorded.** Each one is logged under
  `turns/<job>` with its activity id. The reply shows "Crew LLM turns: N (not charged)", and adds
  "Crew turns run more than once: …" if Catalyst re-ran one. A normal job has 7.
- **The reply comes from the work record**, not from the crew's last words: the brief, the saved
  version, the graph counts and the ledger table.

### 3. In-process mode runs the same workflow

With no Catalyst settings, `inline.py` drives Diagrid's `agent_workflow` generator itself. It
resolves activities by name and numbers task ids as Dapr does, and it runs each activity in a worker
thread with its own event loop. In-process mode and the tests therefore run the same workflow,
activities and tools as durable mode. They just have no history to resume from: a pending in-process
run is reported lost.

### 4. Runtime environment

- CrewAI writes under HOME as soon as an Agent is built: its data folder, a credentials key and
  `~/.config/crewai`. On a read-only root filesystem it crashes with PermissionError.
  `runtime_env.prepare()` runs before crewai is imported and points HOME at
  `<tempdir>/brief-crew-home`, or at `/dev/shm/brief-crew-home` when there is no temp dir, but only
  when HOME is not writable.
- CrewAI's own telemetry, tracking, tracing and version check are off (`CREWAI_*`, set by default
  only). `OTEL_SDK_DISABLED` is never set, so the agent's own OTel export keeps working.
- OpenTelemetry is pinned `>=1.45.1,<1.46`, not `<1.40` as in brief-graph. crewai 1.15.39 and later,
  which `diagrid[crewai]` requires, needs SDK `>=1.45.1`. dapr-agents imports
  `opentelemetry.sdk._logs.LoggingHandler`, which exists through 1.45.x (checked in the wheels) and
  was removed in 1.46. A test imports `dapr_agents.agents.base` and `LoggingHandler`.

## Kept from brief-graph-diagrid (copied into this agent)

- Streaming card with the `urn:nasiko:a2a:resumable-tasks:v1` extension.
- GetTask collecting a run Catalyst finished on the new pod, plus the fallback where the next
  message delivers a pending run.
- The `CRASH_AT_STEP` switch, once per job.
- `/dev/shm` scratch for Relate.
- The MCP and trace kit.

## 1.1.0: brought level with brief-graph-diagrid 1.1.5

- **Its own graph file, `briefs/brief-crew/graph.rl`.** The workspace lets only the agent that first
  wrote a file overwrite it. The shared `briefs/graph.rl` meant whichever brief agent wrote it first
  blocked every other one's `graph` step ("permission denied: this file was written by another
  agent"). brief-graph-diagrid 1.1.6 moved to `briefs/brief-graph/graph.rl` for the same reason.
- **Approval pauses.** A tool under a Nasiko `ask` rule raises `ApprovalNeeded`. The step is not
  charged, the work record keeps a `pause`, every later step call is refused as paused, and the
  conductor is offered no more tools, so the run ends. The job record moves to `awaiting_approval`
  with the run's part. The next message clears the pause and runs the same part again: the steps that
  finished are refused as already done (not run or charged again) and the paused step calls its tool
  again. Cancel stops the job.
- **Retry-safe writes.** `graph` reads the graph first and writes nothing when this job's brief is
  already in it; `save` claims `attempt/<job>/save` and on a repeat reads the file back and writes
  nothing when it already holds the brief. Either marks its result `replayed`, and the reply lists
  it under "Replayed after a restart". A step Catalyst re-runs is still charged again, as before:
  that is the repeat the ledger shows.
- **Recovery note** naming the steps the old process finished and where the new one took over
  (`ledger.resumed_split`, `prompts.recovered_note`).
- **Logs over OTLP** (`OTEL_LOGS_EXPORTER`, default on), flushed before a `CRASH_AT_STEP` exit, so
  a killed process's last lines reach the agent's Activity tab.
