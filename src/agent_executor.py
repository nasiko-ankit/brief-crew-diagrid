"""A2A executor (a2a-sdk 1.x): one turn per message, keyed by contextId.

A question pauses the task as `input-required` with the platform's structured-options block on the
status message, so the chat shows the sources as buttons. The answer arrives as the next message
in the same conversation; the job record (job.py) knows it is an answer, not a new request.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime

from a2a.helpers import get_text_parts, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Artifact, Message, Role, Task, TaskState
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from job import BriefAgent, Outcome, Request
from nasiko_trace import extract_traceparent
from store import Kv
from telemetry import request_otel_context

logger = logging.getLogger(__name__)

FAILED_TEXT = "I couldn't finish this request: a platform call failed. Please try again."
NO_TRACE_TEXT = "This request carried no trace context, which the platform's tools require. Send it through Nasiko."


def utc_today() -> date:
    return datetime.now(UTC).date()


def user_text(context: RequestContext) -> str:
    """The first text part: the platform appends org policy and agent knowledge as later parts."""
    message = context.message
    texts = get_text_parts(message.parts) if message is not None else []
    return texts[0] if texts else ""


def inbound_traceparent(context: RequestContext) -> str | None:
    header = extract_traceparent(context)
    if header:
        return header
    extracted = request_otel_context.get()
    if extracted is None or not trace.get_current_span(extracted).get_span_context().is_valid:
        return None
    carrier: dict[str, str] = {}
    TraceContextTextMapPropagator().inject(carrier, context=extracted)
    return carrier.get("traceparent")


def finished_task(task: Task, outcome: Outcome) -> Task:
    """A copy of `task` as the live turn would have left it: the question (input-required, with the
    options as metadata on the status message) or the brief (completed, as artifact and message)."""
    done = Task()
    done.CopyFrom(task)
    message = Message(role=Role.ROLE_AGENT, task_id=task.id, context_id=task.context_id,
                      message_id=uuid.uuid4().hex, parts=[new_text_part(outcome.reply)],
                      metadata=outcome.question)
    done.status.state = (TaskState.TASK_STATE_INPUT_REQUIRED if outcome.question is not None
                         else TaskState.TASK_STATE_COMPLETED)
    done.status.message.CopyFrom(message)
    done.status.timestamp.GetCurrentTime()
    if outcome.question is None:
        done.artifacts.append(Artifact(artifact_id=uuid.uuid4().hex, name="brief",
                                       parts=[new_text_part(outcome.reply)]))
    return done


class BriefExecutor(AgentExecutor):
    def __init__(self, agent: BriefAgent, model: str, kv: Kv, today: Callable[[], date] = utc_today):
        self._agent = agent
        self._model = model
        self._kv = kv
        self._today = today

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        stored = context.current_task
        task = stored or new_task_from_user_message(context.message)
        if stored is None:
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()

        traceparent = inbound_traceparent(context)
        if not traceparent:
            await self._reply(updater, Outcome(NO_TRACE_TEXT))
            return
        request = Request(kv=self._kv, traceparent=traceparent, model=self._model,
                          today=self._today().isoformat())
        tracer = trace.get_tracer("brief-crew")
        parent_ctx = request_otel_context.get() or otel_context.Context()
        with tracer.start_as_current_span("brief_crew.request", context=parent_ctx) as span:
            span.set_attribute("session.id", task.context_id)
            try:
                outcome = await self._agent.answer(user_text(context), task.context_id, request)
            except Exception as e:
                logger.exception("brief-crew turn failed")
                span.record_exception(e)
                await updater.update_status(TaskState.TASK_STATE_FAILED,
                                            message=updater.new_agent_message([new_text_part(FAILED_TEXT)]))
                return
            await self._reply(updater, outcome)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is not None:
            await TaskUpdater(event_queue, task.id, task.context_id).cancel()

    @staticmethod
    async def _reply(updater: TaskUpdater, outcome: Outcome) -> None:
        text = [new_text_part(outcome.reply)]
        if outcome.question is not None:
            await updater.update_status(TaskState.TASK_STATE_INPUT_REQUIRED,
                                        message=updater.new_agent_message(text, metadata=outcome.question))
            return
        await updater.add_artifact(text, name="brief")
        await updater.update_status(TaskState.TASK_STATE_COMPLETED, message=updater.new_agent_message(text))
