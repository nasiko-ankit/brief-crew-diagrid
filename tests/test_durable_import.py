"""Durable mode's imports load, and Diagrid's workflow calls our activities. Durable mode runs only
when the DAPR_* settings are present, so without these a dependency break (an OpenTelemetry release
removing a name dapr-agents imports) or a renamed activity shows up only after deploy."""

import json
from pathlib import Path

import pytest


def test_the_diagrid_crewai_runner_imports():
    from diagrid.agent.crewai import DaprWorkflowAgentRunner

    assert DaprWorkflowAgentRunner is not None


def test_dapr_agents_still_finds_the_logging_handler_it_imports():
    """dapr-agents imports opentelemetry.sdk._logs.LoggingHandler; OpenTelemetry SDK 1.46 removed it."""
    import dapr_agents.agents.base  # noqa: F401
    from opentelemetry.sdk._logs import LoggingHandler

    assert LoggingHandler is not None


def test_our_runner_registers_our_activities_under_the_names_the_workflow_calls():
    from diagrid.agent.crewai import DaprWorkflowAgentRunner, workflow

    import activities
    import durable

    assert issubclass(durable._runner_class(), DaprWorkflowAgentRunner)
    # agent_workflow schedules these two functions; unregistered, Dapr resolves them by __name__.
    assert workflow.call_llm_activity.__name__ == activities.LLM_ACTIVITY
    assert workflow.execute_tool_activity.__name__ == activities.TOOL_ACTIVITY
    assert set(activities.ACTIVITIES) == {activities.LLM_ACTIVITY, activities.TOOL_ACTIVITY}


@pytest.mark.parametrize("env, requested, missing", [
    ({}, False, 3),
    ({"DAPR_HTTP_ENDPOINT": "h"}, True, 2),
    ({"DAPR_HTTP_ENDPOINT": "h", "DAPR_GRPC_ENDPOINT": "g", "DAPR_API_TOKEN": "t"}, True, 0),
])
def test_catalyst_is_switched_on_by_environment_only(env, requested, missing):
    import durable

    assert durable.catalyst_requested(env) is requested
    assert len(durable.missing_settings(env)) == missing


def test_the_card_declares_streaming():
    """The platform recovers a reply cut by a restart only from an open stream: without streaming it
    falls back to a blocking call, and a crash then fails the turn before any task id is seen."""
    doc = json.loads((Path(__file__).resolve().parent.parent / "AgentCard.json").read_text())
    assert doc["capabilities"]["streaming"] is True
