"""Compiled LangGraph StateGraph with SQLite Checkpointer and HITL Resume (Phase 5).

Builds the 9-node ShopKart support graph using langgraph.graph.StateGraph,
persistent SqliteSaver checkpoints, genuine interrupt()/Command(resume=...)
human-in-the-loop approval, stream-based execution tracing, and Mermaid export.
"""

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

import classifier
import config
import database
import nodes
import routing
from state import SupportState

DEFAULT_RECURSION_LIMIT: int = 15


def generate_thread_id() -> str:
    """Generate a unique LangGraph thread identifier for a workflow execution."""
    return f"thread-{uuid.uuid4().hex[:12]}"


def create_sqlite_checkpointer(
    checkpoint_db_path: Optional[Path | str] = None,
) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Create a persistent LangGraph SqliteSaver checkpointer and its SQLite connection.

    Caller is responsible for closing the returned sqlite3.Connection when finished
    (or use the open_support_graph() context manager).
    """
    path = Path(checkpoint_db_path) if checkpoint_db_path is not None else config.CHECKPOINT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


def build_support_graph(
    *,
    classifier_llm: Any = None,
    rag_llm: Any = None,
    offline_classifier: Optional[
        Callable[[str, list[Any]], classifier.ClassificationResult]
    ] = None,
    use_offline_mock: bool = False,
    reference_date: Optional[date | str] = None,
    db_path: Optional[Path | str] = None,
    checkpointer: Any = None,
):
    """Build and compile the ShopKart LangGraph StateGraph.

    Pass db_path (initialized via database.init_database) and a persistent checkpointer
    (e.g., SqliteSaver) to enable SQLite-backed refund persistence and genuine
    human-in-the-loop interrupt()/Command(resume=...) workflows.
    """
    builder = StateGraph(SupportState)

    builder.add_node(
        "classify_intent",
        partial(
            nodes.classify_intent_node,
            llm=classifier_llm,
            offline_classifier=offline_classifier,
            use_offline_mock=use_offline_mock,
        ),
    )
    builder.add_node(
        "order_status",
        partial(nodes.order_status_node, db_path=db_path),
    )
    builder.add_node(
        "refund_policy",
        partial(
            nodes.refund_policy_node,
            llm=rag_llm,
            use_offline_mock=use_offline_mock,
            reference_date=reference_date,
            db_path=db_path,
        ),
    )
    builder.add_node(
        "product_rag",
        partial(
            nodes.product_rag_node,
            llm=rag_llm,
            use_offline_mock=use_offline_mock,
        ),
    )
    builder.add_node("other_help_menu", nodes.other_help_menu_node)
    builder.add_node(
        "process_refund",
        partial(
            nodes.process_refund_node,
            reference_date=reference_date,
            db_path=db_path,
        ),
    )
    builder.add_node(
        "human_approval",
        partial(nodes.human_approval_node, db_path=db_path),
    )
    builder.add_node("escalate_human", nodes.escalate_human_node)
    builder.add_node("respond", nodes.respond_node)

    builder.add_edge(START, "classify_intent")

    builder.add_conditional_edges(
        "classify_intent",
        routing.route_after_classification,
        {route: route for route in routing.CLASSIFICATION_ROUTES},
    )
    builder.add_conditional_edges(
        "refund_policy",
        routing.route_after_refund_policy,
        {route: route for route in routing.REFUND_POLICY_ROUTES},
    )
    builder.add_conditional_edges(
        "human_approval",
        routing.route_after_human_approval,
        {route: route for route in routing.HUMAN_APPROVAL_ROUTES},
    )

    builder.add_edge("order_status", "respond")
    builder.add_edge("product_rag", "respond")
    builder.add_edge("other_help_menu", "respond")
    builder.add_edge("process_refund", "respond")
    builder.add_edge("escalate_human", "respond")
    builder.add_edge("respond", END)

    return builder.compile(checkpointer=checkpointer)


@contextmanager
def open_support_graph(
    *,
    db_path: Optional[Path | str] = None,
    checkpoint_db_path: Optional[Path | str] = None,
    classifier_llm: Any = None,
    rag_llm: Any = None,
    offline_classifier: Optional[
        Callable[[str, list[Any]], classifier.ClassificationResult]
    ] = None,
    use_offline_mock: bool = False,
    reference_date: Optional[date | str] = None,
    init_db: bool = True,
) -> Iterator[Any]:
    """Context manager that initializes SQLite, opens a persistent SqliteSaver, and closes cleanly."""
    app_db = Path(db_path) if db_path is not None else config.APP_DB_PATH
    ckpt_db = (
        Path(checkpoint_db_path)
        if checkpoint_db_path is not None
        else config.CHECKPOINT_DB_PATH
    )
    if init_db:
        database.init_database(app_db)

    saver, conn = create_sqlite_checkpointer(ckpt_db)
    try:
        compiled = build_support_graph(
            classifier_llm=classifier_llm,
            rag_llm=rag_llm,
            offline_classifier=offline_classifier,
            use_offline_mock=use_offline_mock,
            reference_date=reference_date,
            db_path=app_db,
            checkpointer=saver,
        )
        yield compiled
    finally:
        conn.close()


def _routing_decision_for_node(node_name: str, current_state: SupportState) -> Optional[str]:
    """Record the actual deterministic routing decision after conditional-branch nodes."""
    if node_name == "classify_intent":
        return routing.route_after_classification(current_state)
    if node_name == "refund_policy":
        return routing.route_after_refund_policy(current_state)
    if node_name == "human_approval":
        return routing.route_after_human_approval(current_state)
    if node_name in {
        "order_status",
        "product_rag",
        "other_help_menu",
        "process_refund",
        "escalate_human",
    }:
        return "respond"
    if node_name == "respond":
        return "__end__"
    return None


def _extract_interrupt_payload(interrupt_chunk: Any) -> Any:
    """Extract the plain dictionary payload from a LangGraph Interrupt tuple/object."""
    if isinstance(interrupt_chunk, (tuple, list)) and interrupt_chunk:
        first = interrupt_chunk[0]
        return getattr(first, "value", first)
    return getattr(interrupt_chunk, "value", interrupt_chunk)


def _stream_graph_execution(
    compiled_graph: Any,
    stream_input: Any,
    *,
    thread_id: str,
    recursion_limit: int,
    starting_step: int = 0,
) -> dict[str, Any]:
    """Run compiled_graph.stream() and capture real node updates and interrupt events."""
    run_config: dict[str, Any] = {
        "recursion_limit": recursion_limit,
        "configurable": {"thread_id": thread_id},
    }
    stream_trace: list[dict[str, Any]] = []
    final_state: dict[str, Any] = {}
    pending_updates: list[tuple[str, dict[str, Any]]] = []
    step_counter = starting_step
    interrupted = False
    interrupt_payload: Any = None

    for mode, chunk in compiled_graph.stream(
        stream_input,
        config=run_config,
        stream_mode=["updates", "values"],
    ):
        if mode == "updates" and isinstance(chunk, dict):
            if "__interrupt__" in chunk:
                interrupted = True
                interrupt_payload = _extract_interrupt_payload(chunk["__interrupt__"])
                step_counter += 1
                stream_trace.append(
                    {
                        "step": step_counter,
                        "event": "interrupt",
                        "node": "human_approval",
                        "thread_id": thread_id,
                        "payload": interrupt_payload,
                        "workflow_status": "pending_human_approval",
                    }
                )
                continue

            for node_name, node_delta in chunk.items():
                pending_updates.append(
                    (node_name, node_delta if isinstance(node_delta, dict) else {})
                )
        elif mode == "values" and isinstance(chunk, dict):
            final_state = chunk
            while pending_updates:
                node_name, node_delta = pending_updates.pop(0)
                step_counter += 1
                safe_keys = [k for k in node_delta.keys() if k != "execution_trace"]
                stream_trace.append(
                    {
                        "step": step_counter,
                        "event": "node_executed",
                        "node": node_name,
                        "thread_id": thread_id,
                        "updated_fields": safe_keys,
                        "routing_decision": _routing_decision_for_node(node_name, final_state),
                        "workflow_status": final_state.get("workflow_status", ""),
                    }
                )

    executed_nodes = [
        entry["node"] for entry in stream_trace if entry.get("event") == "node_executed"
    ]
    return {
        "thread_id": thread_id,
        "interrupted": interrupted,
        "interrupt_payload": interrupt_payload,
        "final_state": final_state,
        "executed_nodes": executed_nodes,
        "stream_trace": stream_trace,
    }


def run_support_graph(
    compiled_graph: Any,
    initial_state: SupportState,
    *,
    thread_id: Optional[str] = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> dict[str, Any]:
    """Execute the compiled LangGraph with a unique thread_id and genuine stream tracing."""
    resolved_thread_id = thread_id or initial_state.get("thread_id") or generate_thread_id()
    # Copy shallowly so caller's input dictionary is never mutated
    run_state = dict(initial_state)
    run_state["thread_id"] = resolved_thread_id

    result = _stream_graph_execution(
        compiled_graph,
        run_state,
        thread_id=resolved_thread_id,
        recursion_limit=recursion_limit,
    )
    return result


def resume_support_graph(
    compiled_graph: Any,
    *,
    thread_id: str,
    decision_payload: dict[str, Any],
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> dict[str, Any]:
    """Resume an interrupted LangGraph workflow using Command(resume=...) and thread_id.

    Validates that the checkpoint exists and is genuinely paused at an interrupt
    before resuming. Does not restart classification or create a new refund request.
    """
    if not isinstance(thread_id, str) or not thread_id.strip():
        return {
            "resumed": False,
            "status": "invalid_thread_id",
            "thread_id": thread_id,
            "error": "A valid non-empty thread_id is required to resume a workflow.",
            "interrupted": False,
            "interrupt_payload": None,
            "final_state": {},
            "executed_nodes": [],
            "stream_trace": [],
        }

    clean_thread_id = thread_id.strip()
    run_config = {"configurable": {"thread_id": clean_thread_id}}

    try:
        snapshot = compiled_graph.get_state(run_config)
    except Exception as exc:
        return {
            "resumed": False,
            "status": "checkpoint_error",
            "thread_id": clean_thread_id,
            "error": f"Failed to inspect checkpoint state: {exc}",
            "interrupted": False,
            "interrupt_payload": None,
            "final_state": {},
            "executed_nodes": [],
            "stream_trace": [],
        }

    if snapshot is None or not snapshot.values:
        return {
            "resumed": False,
            "status": "invalid_thread_id",
            "thread_id": clean_thread_id,
            "error": f"No saved workflow checkpoint was found for thread_id '{clean_thread_id}'.",
            "interrupted": False,
            "interrupt_payload": None,
            "final_state": {},
            "executed_nodes": [],
            "stream_trace": [],
        }

    pending_interrupts = getattr(snapshot, "interrupts", ())
    if not pending_interrupts:
        return {
            "resumed": False,
            "status": "not_interrupted",
            "thread_id": clean_thread_id,
            "error": (
                f"Workflow for thread_id '{clean_thread_id}' is not paused awaiting approval "
                "(it may already have completed or been resumed)."
            ),
            "interrupted": False,
            "interrupt_payload": None,
            "final_state": dict(snapshot.values),
            "executed_nodes": [],
            "stream_trace": [],
        }

    existing_trace_len = len(snapshot.values.get("execution_trace", []))
    resumed_result = _stream_graph_execution(
        compiled_graph,
        Command(resume=decision_payload),
        thread_id=clean_thread_id,
        recursion_limit=recursion_limit,
        starting_step=existing_trace_len,
    )
    return {
        "resumed": True,
        "status": "resumed_completed" if not resumed_result["interrupted"] else "resumed_interrupted",
        **resumed_result,
    }


def export_mermaid_diagram(compiled_graph: Any) -> str:
    """Export the Mermaid flowchart directly from the actual compiled LangGraph."""
    return compiled_graph.get_graph().draw_mermaid()
