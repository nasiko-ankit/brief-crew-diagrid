"""Card text, shared by __main__.py (the served card) and AgentCard.json (checked by a test)."""

AGENT_NAME = "brief-crew-diagrid"
AGENT_VERSION = "1.1.0"
AGENT_FRAMEWORK = "crewai"
AGENT_DESCRIPTION = (
    "Writes a short research brief on any topic in seven durable steps, run by a CrewAI crew: plans a "
    "web search, runs it, shortlists three sources and asks you which one to read in full, reads it, "
    "writes the brief, adds it to a Relate (Neo4j) graph file kept in your workspace (briefs/brief-crew/graph.rl) "
    "and saves the brief there as markdown. Each step costs 2 of the job's 14 credits and the reply "
    "ends with the credit ledger, so a step that ran twice shows up at once. Built to test durable "
    "execution with Diagrid Catalyst: kill the agent mid-job and it resumes without repeating "
    "finished steps."
)

SKILL_ID = "research-brief"
SKILL_NAME = "Research brief"
SKILL_DESCRIPTION = (
    "A sourced brief on one topic: search, a human choice of source, the brief, a graph entry in "
    "briefs/brief-crew/graph.rl and a markdown file in the workspace, with a per-step credit ledger."
)
SKILL_TAGS = ["research", "brief", "web search", "knowledge graph", "relate", "neo4j", "durable", "diagrid",
              "crewai"]
SKILL_EXAMPLES = [
    "Brief me on the latest Nvidia AI chip announcements.",
    "What changed in the EU AI Act this month?",
    "Research brief: Dapr workflows in production.",
]

# Opt-in for the platform: when this agent's reply stream is cut by a restart, it asks for the task
# with GetTask and replays the finished result instead of reporting the connection lost.
RESUMABLE_EXTENSION_URI = "urn:nasiko:a2a:resumable-tasks:v1"
RESUMABLE_EXTENSION_DESCRIPTION = "Finishes a task interrupted by a restart when asked with GetTask"
