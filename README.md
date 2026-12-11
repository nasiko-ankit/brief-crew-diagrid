# brief-crew-diagrid

A research-brief agent for [Nasiko](https://nasiko.io) that survives crashes. Ask it about any
topic. It searches the web, lets you pick the best source, reads it, and writes a short brief.
It records the brief in a graph and saves it to your workspace. Kill the agent halfway through
and it carries on where it stopped, without redoing or re-charging finished steps.

Version **1.1.0** · A2A agent · CrewAI · optional durable mode on Diagrid Catalyst (hosted Dapr)

The same job as [brief-graph-diagrid](https://github.com/nasiko-ankit/brief-graph-diagrid) (LangGraph), run by a CrewAI crew instead.

---

## What the agent does

One job is **seven steps in two runs**. Between the runs it asks you a question:

```
You: "Write a brief on solid-state batteries"

Run 1   plan ─► search ─► shortlist          then asks: "Which source should I read in full? 1, 2 or 3"
                                             (the job waits here; nothing else runs)
You: "2"

Run 2   read ─► write ─► graph ─► save        then replies with the brief and the credit ledger
```

| Step | What happens | Tool it calls |
|---|---|---|
| **plan** | The LLM turns your request into a topic and a search query | LLM |
| **search** | Runs a web search | `firecrawl_search` (MCP) |
| **shortlist** | Picks three sources and asks you to choose one (human-in-the-loop) | LLM |
| **read** | Reads the chosen page in full as markdown | `firecrawl_scrape` (MCP) |
| **write** | Writes the brief from that page | LLM |
| **graph** | Adds the topic, the brief and its sources to a Relate (Neo4j's embedded graph database) file, `briefs/brief-crew/graph.rl`, in your workspace | `read_file`, `save_file` (MCP) |
| **save** | Saves the brief as `briefs/<topic>-<job>.md` in your workspace | `save_file` (MCP) |

### How the crew runs it

One CrewAI **conductor** agent holds seven tools, one per step (`plan_search`, `search_web`,
`shortlist_sources`, `read_source`, `write_brief`, `add_to_graph`, `save_brief`). For each part it is
offered only that part's tools, and it must call exactly one per turn. The tools take no arguments:
what a step works on and what it produces live in a per-job work record in Nasiko's agent state
store, so the model cannot change a step's input. The steps themselves are fixed code (the same as
brief-graph's); the model only decides the order, and a step called out of order, or a second time,
is refused without being charged.

### The credit ledger

Each step costs **2 of the job's 14 credits**. Every reply ends with a ledger of the steps that
ran, which process ran each one (a new id on every start), which workflow activity, and what each
step called. The conductor's own LLM turns are not charged, but they are counted ("Crew LLM turns:
N"; a normal job has 7). If a step
ever ran twice, for example because a restart repeated it, the ledger shows it at once. A step
that would go over the budget is refused.

### What "durable" means here

Without Catalyst, the crew runs the same workflow inside the agent process. If the pod dies mid-job, that run is
lost.

With Catalyst settings present (see [Durable mode](#durable-mode-diagrid-catalyst)),
**every part of a job is a Dapr workflow** (Diagrid's CrewAI runner, `diagrid[crewai]`), and every
conductor turn and every tool call is a durable activity:

- **Crash recovery.** Kill the pod mid-job. On the new pod the workflow continues from the last
  finished step. Finished steps are not run or charged again. If your chat connection broke,
  Nasiko asks the agent for the task (A2A `GetTask`) and delivers the finished result. The card
  advertises this with the `urn:nasiko:a2a:resumable-tasks:v1` extension.
- **Retry-safe writes.** Workflow activities are *at least once*: a step can be repeated after a
  crash, and the ledger charges the repeat so you can see it. The `graph` and `save` steps check whether their earlier attempt already wrote the file
  before writing again. If so, the reply lists the step under "Replayed after a restart" and no
  duplicate is written.
- **Where the job stands.** The agent keeps a small job record per conversation in Nasiko's agent
  state store: waiting for your choice, waiting for an approval, or running. A new message after
  a crash delivers what Catalyst finished. It does not start a second job.

### Approvals

If a tool the agent needs is set to **Ask** on Nasiko (for example `save_file`), the step pauses
(uncharged) and Nasiko shows an approval request. Approve it and send any message: the crew runs
that part again, the steps that already finished are refused as done (not run or charged again),
and the paused step makes its call again. Reply **Cancel** to stop the job.

---

## Run it on Nasiko

You need a Nasiko account that can deploy agents. Every setup step can be done in the **UI** or
with the **CLI**; pick either, or mix them.

### What Nasiko gives the agent

You don't set an LLM key, an MCP token or a state URL yourself. Nasiko injects them when it
deploys the agent:

| Nasiko piece | What the agent receives | What you choose |
|---|---|---|
| **LLM router** | `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, pointing at the router. Every model call is traced, costed and counted against your budgets; the agent never holds a real provider key | Which model: attach an LLM config. With none, the platform default is used; if the platform sets no model, the agent asks for `gpt-4o-mini`. The conductor needs a model with **tool calling**, and the plan and shortlist steps ask for JSON, so pick a capable chat model |
| **MCP gateway** | `MCP_GATEWAY_URL`, `MCP_GATEWAY_TOKEN` | Which tools the agent may use, and whether each one runs, asks first, or is blocked |
| **Agent state store** | `NASIKO_STATE_URL`, `NASIKO_AGENT_TOKEN` | Nothing |

The agent needs these MCP tools:

- **`firecrawl_search`, `firecrawl_scrape`**: from a Firecrawl MCP server you register (any server
  exposing those two names works). Access is deny-by-default: until you enable it for the agent,
  the search step fails with "the platform did not grant this agent the 'firecrawl_search' tool".
- **`read_file`, `save_file`**: from Nasiko's built-in **workspace** server, which is on for every
  agent on Nasiko Enterprise. Nothing to set up; the brief and the graph file appear in your
  workspace under `briefs/`.

If the gateway's tool search is on and a tool isn't in the agent's first listing, the agent
finds it with `nasiko_search_tools` and calls it through `nasiko_call_tool`. No setup needed.

---

### Option A: the UI

**1. Deploy the agent**

1. Open **Agents → Deploy an agent**.
2. Choose **From GitHub** (connect GitHub, pick this repository, branch `main`) or **Upload a
   zip** (zip this folder with `AgentCard.json` and `Dockerfile` at the top level, and drop it on
   the page).
3. **Name**: `brief-crew-diagrid`. Leave **Version** empty (Nasiko reads `1.1.0` from
   `AgentCard.json`) and **Ports** at `8000`.
4. Click **Deploy** and wait for the build. The agent shows as **Running** under **Agents**.

**2. Choose the model (LLM router)**

1. Open **LLM router → Configs** and create a config: provider, model, optional fallback models,
   and optionally your own provider key (stored as a secret).
2. Under **LLM router → Agents**, attach it to `brief-crew-diagrid`. Or mark the config as **your
   default** so it applies to every agent of yours that has none attached.

**3. Give it its tools (MCP gateway)**

1. Open **MCP servers → Register server**. Enter Firecrawl's remote MCP URL (from Firecrawl's
   docs) and your Firecrawl API key, with the auth type Firecrawl's docs give.
2. Open the server, go to **Agents**, and enable it for `brief-crew-diagrid` (or use the agent's
   own **MCP** tab).
3. Optional: on the agent's **MCP** tab, set a tool to **Allow** (runs without asking), **Ask**
   (pauses for your approval each call) or **Block**. Set `save_file` to **Ask** to see the
   [approval flow](#approvals).

**4. (Optional) Turn on durable mode**

Follow [Durable mode](#durable-mode-diagrid-catalyst) to get the three Catalyst values. Add them
as **Environment variables** under **Advanced: ports, environment, storage** when you deploy
(redeploy if the agent is already running).

**5. Chat**

1. Open **Chat**, pick `brief-crew-diagrid` (or let Nasiko route to it), and ask something like
   *"Write a brief on solid-state batteries."*
2. It replies with three sources and asks which to read. Answer `1`, `2` or `3`.
3. It replies with the brief, where it saved it, and the credit ledger.
4. Open **Sessions** to see the trace: each step, every LLM call with its tokens and cost, and
   every MCP tool call.

---

### Option B: the CLI

Install the `nasiko` CLI and sign in to your Nasiko server first:

```sh
nasiko connect https://<your-nasiko-host> --name mynasiko
nasiko use mynasiko
nasiko auth login
```

**1. Deploy the agent** (run from inside this folder)

```sh
nasiko upload . --name brief-crew-diagrid --port 8000   # waits for the build
nasiko ps                                                # shows it running
```

**2. Choose the model (LLM router)**

```sh
nasiko llm-config providers                               # valid provider/model values
nasiko llm-config create --name briefs --provider openai --model gpt-4o-mini
nasiko llm-config attach brief-crew-diagrid briefs
nasiko llm-config get brief-crew-diagrid                 # the resolved config
```

To use your own provider key, add `--api-key-secret OPENAI_KEY --secret-value <key>` to `create`.
To apply it to all your agents instead, add `--default`.

**3. Give it its tools (MCP gateway)**

```sh
# Register Firecrawl (URL and auth type from Firecrawl's docs), then store your API key.
nasiko mcp connector register firecrawl <FIRECRAWL_MCP_URL> --auth-type bearer --display-name Firecrawl
nasiko mcp connector list                                 # note the Firecrawl connector's ID
nasiko mcp credential set <FIRECRAWL_CONNECTOR_ID>        # prompts for the key, hidden
nasiko mcp credential status <FIRECRAWL_CONNECTOR_ID>     # should report connected

# Let the agent use it.
nasiko mcp agent-tools enable brief-crew-diagrid <FIRECRAWL_CONNECTOR_ID>
nasiko mcp agent-tools connectors brief-crew-diagrid     # Firecrawl and workspace both enabled
```

Optional tool rules (`allow`, `ask` or `block`). For example, ask before every save:

```sh
nasiko mcp agent-tools set-rule brief-crew-diagrid <WORKSPACE_CONNECTOR_ID> save_file ask
nasiko mcp agent-tools rules brief-crew-diagrid
```

**4. (Optional) Turn on durable mode**

Follow [Durable mode](#durable-mode-diagrid-catalyst) to get the three Catalyst values, then:

```sh
nasiko secrets set DAPR_HTTP_ENDPOINT <project HTTP endpoint> --agent brief-crew-diagrid
nasiko secrets set DAPR_GRPC_ENDPOINT <project gRPC endpoint> --agent brief-crew-diagrid
nasiko secrets set DAPR_API_TOKEN     <this App ID's API token> --agent brief-crew-diagrid
nasiko restart brief-crew-diagrid
nasiko logs brief-crew-diagrid -n 50   # look for "durable mode: each run is a Catalyst workflow"
```

**5. Chat**

```sh
nasiko chat --agent brief-crew-diagrid
```

Type *"Write a brief on solid-state batteries"*, answer `1`, `2` or `3` when it asks which source
to read, and it replies with the brief and the credit ledger. `nasiko sessions` lists your
sessions.

---

### Durable mode: Diagrid Catalyst

Without it the agent works fully but runs in process (no crash recovery).

1. In [Diagrid Catalyst](https://www.diagrid.io/catalyst), create a project and an **App ID for
   this agent alone**. Two agents sharing one App ID would take each other's workflow work.
2. Note the project's HTTP endpoint, its gRPC endpoint and the App ID's API token. They become
   `DAPR_HTTP_ENDPOINT`, `DAPR_GRPC_ENDPOINT` and `DAPR_API_TOKEN` (UI step 4 or CLI step 4).
3. The agent logs `durable mode: each part of a job is a Catalyst workflow` at start. If only some of the
   three are set, it logs which are missing and runs in process.

No Dapr sidecar is needed: the agent connects out to Catalyst; Catalyst never calls in.

### Try a crash

With durable mode on, delete the agent's pod (or restart the agent) while run 2 is going. Nasiko
recovers the reply, and the ledger shows each step once. To crash at a precise step, set
`CRASH_AT_STEP` to a step name (for example `write`) the same way as the Catalyst values. The
process exits the first time a job reaches that step, once per job; the restarted pod carries on
normally.

### Troubleshooting

**"Step 'graph' stopped: could not save … permission denied: this file was written by another
agent"**. Nasiko's workspace lets only the agent that first wrote a file overwrite it. Before 1.1.0
this agent used the shared path `briefs/graph.rl`, which other brief agents also wrote. 1.1.0 keeps
its graph in `briefs/brief-crew/graph.rl`, so another agent's file can't block it. If you still see
the error, the file at that path was written by a different deployment of this agent (deleted and
uploaded again, so it has a new ID). Delete the file from your workspace; the next job creates it
again.

---

## Run it locally

```sh
docker build -t brief-crew-diagrid .
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=sk-... \
  -e MCP_GATEWAY_URL=... -e MCP_GATEWAY_TOKEN=... \
  brief-crew-diagrid
```

It serves A2A (JSON-RPC, streaming) on port 8000. Outside Nasiko there is no gateway or state
store unless you provide them. Without an MCP gateway, the search step reports that the tool
isn't available.

### All settings

| Variable | Set by Nasiko? | Purpose |
|---|---|---|
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` (or `MODEL`) | yes | LLM access (default model `gpt-4o-mini`) |
| `MCP_GATEWAY_URL`, `MCP_GATEWAY_TOKEN` | yes | MCP tools |
| `MCP_GATEWAY_TIMEOUT_SECS` | no | Per-call gateway timeout |
| `NASIKO_STATE_URL`, `NASIKO_AGENT_TOKEN` | yes | Durable job records and key-value state |
| `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_SERVICE_NAME`, `OTEL_LOGS_EXPORTER` | yes | Traces and logs |
| `DAPR_HTTP_ENDPOINT`, `DAPR_GRPC_ENDPOINT`, `DAPR_API_TOKEN` | no, you set them | Durable mode on Catalyst |
| `CRASH_AT_STEP` | no | Testing only: exit at the named step |
| `CREWAI_*` | set by the agent | CrewAI's own telemetry, tracking and version check are switched off; its data folder moves to a temp dir when `HOME` is read-only |

## Code map

| File | What it holds |
|---|---|
| `src/__main__.py` | Start-up: A2A server, in-process vs durable |
| `src/job.py` | The job's two parts, the per-conversation job record, the reply |
| `src/crew.py` | The CrewAI conductor and its seven step tools |
| `src/conductor.py` | One conductor LLM turn, through Nasiko's LLM router with the trace context |
| `src/activities.py` | The workflow's two activities (conductor turn, tool call) and the per-run turn record |
| `src/steps.py` | The seven steps, and the rules for refusing, pausing and charging them |
| `src/work.py` | The per-job work record |
| `src/durable.py`, `src/inline.py`, `src/recovery.py` | Catalyst runner, the same workflow in process, crash recovery |
| `src/ledger.py` | The credit ledger |
| `src/toolbox.py`, `src/nasiko_mcp.py` | MCP gateway client, tool lookup, approvals |
| `src/graphdb.py` | The Relate graph file |
| `src/nasiko_state.py`, `src/store.py` | Nasiko agent state store client |
| `src/runtime_env.py` | CrewAI settings applied before it is imported |
| `src/telemetry.py`, `src/nasiko_trace.py` | OpenTelemetry |

`PLAN.md` explains the design decisions (why the tools take no arguments, how the trace context
reaches every activity, what changed in 1.1.0).

## Tests

```sh
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

## Licences of notable dependencies

`diagrid` is BUSL-1.1; `crewai` is MIT; `relate-db` is Apache-2.0.
