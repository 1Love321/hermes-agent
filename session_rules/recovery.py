"""Tool effect policy and replay-only notices for incomplete durable batches."""
from collections import Counter


# Tools whose interrupted/dangling execution is safe to discard because they
# cannot mutate either external state or Hermes session state. Unknown/plugin/
# MCP tools stay effect-capable by default.
NO_EFFECT_TOOL_NAMES = frozenset({
    "read_file", "search_files", "session_search", "skill_view", "skills_list",
    "web_extract", "web_search", "vision_analyze", "browser_snapshot",
    "browser_get_images", "browser_console", "read_terminal", "read_window_below",
    "kanban_show", "kanban_list", "kanban_attachments",
})


def tool_may_have_side_effect(tool_name: str) -> bool:
    return tool_name not in NO_EFFECT_TOOL_NAMES


DANGLING_NOTICES = (
    "[Orphan recovery: this tool may have executed before Hermes stopped; its effect is UNKNOWN. Inspect current state before retrying.]",
    "[Orphan recovery: this read-only tool did not complete and had no effect.]",
)


def partial_batch_results(calls, answered):
    """Only project missing actions with a unique pairing key, never invent a durable receipt."""
    from session_rules.turns import _DB_PERSISTED_MARKER, _tc_field, coalesce_tool_call_id, tool_call_id_variants

    owners = Counter(key for call in calls for key in tool_call_id_variants(call))
    for call in calls:
        key = coalesce_tool_call_id(call)
        variants = tool_call_id_variants(call)
        if not key or variants & answered or any(owners[v] != 1 for v in variants):
            continue
        name = _tc_field(_tc_field(call, "function"), "name")
        if isinstance(name, str) and name and tool_may_have_side_effect(name):
            yield {"role": "tool", "tool_call_id": key, "content": DANGLING_NOTICES[0],
                   "effect_disposition": "unknown", _DB_PERSISTED_MARKER: True, "_projected_orphan": True}


def immediate_results(messages, start):
    """Return the matching keys and length of the contiguous tool run only."""
    from session_rules.turns import tool_result_id_variants

    answered = set()
    end = start
    while end < len(messages):
        row = messages[end]
        if not isinstance(row, dict) or row.get("role") != "tool":
            break
        answered.update(tool_result_id_variants(row.get("tool_call_id")))
        end += 1
    return answered, end - start


def ordered_results(calls, results):
    """Interleave replay notices with the original receipt objects in emission order."""
    from session_rules.turns import tool_call_id_variants, tool_result_id_variants

    order = {key: pos for pos, call in enumerate(calls) for key in tool_call_id_variants(call)}

    def position(row):
        keys = tool_result_id_variants(row.get("tool_call_id"))
        return min((order[key] for key in keys if key in order), default=len(calls))

    return sorted(results, key=position)


PROVISIONAL_FINISH_REASONS = frozenset({"verification_required", "verify_hook_continue"})


def is_projected_orphan(msg) -> bool:
    """True when *msg* is a replay-only synthetic orphan-recovery notice."""
    return isinstance(msg, dict) and bool(msg.get("_projected_orphan"))


def without_projected_orphans(messages):
    """Strip replay-only synthetic orphan notices before durable transcript writes."""
    return [m for m in messages if not is_projected_orphan(m)]


def _batch_span(messages: list[dict], start: int, *, merge_run: bool, marker: str, is_codex_interim) -> tuple[int, list]:
    """Return ``(run_end, calls)`` for the durable assistant at *start* (or its mergeable run).

    Mirrors ``_merge_consecutive_assistants``: ``head_finish`` stays the surviving head's finish
    reason across unions and updates only when a provisional head is superseded.
    """
    head_finish = messages[start].get("finish_reason")
    calls = list(messages[start].get("tool_calls") or ())
    run_end = start
    if not merge_run or is_codex_interim(messages[start]):
        return run_end, calls
    n = len(messages)
    while run_end + 1 < n:
        nxt = messages[run_end + 1]
        if not (isinstance(nxt, dict) and nxt.get("role") == "assistant"
                and nxt.get(marker) and not is_codex_interim(nxt)):
            break
        if head_finish in PROVISIONAL_FINISH_REASONS:
            calls = list(nxt.get("tool_calls") or ())
            head_finish = nxt.get("finish_reason")
        elif nxt.get("tool_calls"):
            calls.extend(nxt["tool_calls"])
        run_end += 1
    return run_end, calls


def project_partial_batches(messages: list[dict], *, include_empty: bool = False) -> tuple[list[dict], int]:
    """Check each durable assistant batch before an assistant fold invalidates its persistence stamp.

    When ``include_empty`` is True (store-read replay only), contiguous mergeable durable assistant
    runs are evaluated together and durable batches with zero matching receipts (including when
    followed only by unrelated stray tool rows) also project UNKNOWN notices for side-effecting
    calls so ``prune_unanswered_tool_calls`` cannot erase a crash-after-dispatch call.
    """
    from session_rules.turns import (
        _DB_PERSISTED_MARKER, _is_codex_interim, tool_call_id_variants, tool_result_id_variants,
    )

    projected = []
    repairs = 0
    cursor = 0
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if not (isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get(_DB_PERSISTED_MARKER)
                and (include_empty or msg.get("tool_calls"))):
            i += 1
            continue
        run_end, calls = _batch_span(
            messages, i, merge_run=include_empty, marker=_DB_PERSISTED_MARKER, is_codex_interim=_is_codex_interim,
        )
        i = run_end + 1
        if not calls:
            continue
        answered, count = immediate_results(messages, run_end + 1)
        if (count == 0 and not include_empty) or all(tool_call_id_variants(call) & answered for call in calls):
            continue
        results = messages[run_end + 1:run_end + 1 + count]
        if count > 0 and not include_empty:
            # A stray or live result is not evidence this batch was partially recorded.
            keys = set().union(*(tool_call_id_variants(call) for call in calls))
            if not any(row.get(_DB_PERSISTED_MARKER) and keys & tool_result_id_variants(row.get("tool_call_id"))
                       for row in results):
                continue
        pending = list(partial_batch_results(calls, answered))
        if pending:
            repairs += len(pending)
            projected.extend(messages[cursor:run_end + 1])
            projected.extend(ordered_results(calls, [*results, *pending]))
            cursor = run_end + 1 + count
    if not repairs:
        return messages, 0
    projected.extend(messages[cursor:])
    return projected, repairs


def project_store_read_batches(messages: list[dict]) -> tuple[list[dict], int]:
    """Store-read projection: evaluate mergeable durable runs and include zero-matching-receipt batches."""
    return project_partial_batches(messages, include_empty=True)
