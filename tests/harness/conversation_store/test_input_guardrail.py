"""An input guardrail can screen a prompt the conversation store already holds."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from pydantic_ai import (
    Agent,
    Conversation,
    ConversationTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    capture_run_conversation,
)
from pydantic_ai.conversation_store import ConversationEntry, ConversationStore, InMemoryConversationStore
from pydantic_ai.messages import ModelMessage, SystemPromptPart, sanitize_messages
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai_harness.conversation_store import SqliteConversationStore
from pydantic_ai_harness.guardrails import GuardrailResult, InputGuardrail


@pytest.fixture(params=['memory', 'sqlite'])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> ConversationStore:
    if request.param == 'sqlite':
        return SqliteConversationStore(database=tmp_path / 'chat.db', search_index=True)
    return InMemoryConversationStore()


def _round_trip(conversation: Conversation) -> Conversation:
    return ConversationTypeAdapter.validate_json(ConversationTypeAdapter.dump_json(conversation))


def _lowered_request(system_text: str, user_text: str | None = None) -> ModelRequest:
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    parts: list[Any] = [SystemPromptPart(system_text, timestamp=ts)]
    if user_text is not None:
        parts.append(UserPromptPart(user_text, timestamp=ts))
    with pytest.warns(UserWarning, match='lowered'):
        [request] = sanitize_messages([ModelRequest(parts=parts)], max_authority='user')
    assert isinstance(request, ModelRequest)
    return request


def _guard_record(message: object) -> dict[str, list[list[str]]]:
    assert isinstance(message, ModelRequest) and message.metadata is not None
    return cast(dict[str, list[list[str]]], message.metadata['__pydantic_ai__']['input_guardrail'])


@pytest.mark.parametrize('round_trip', ['neither', 'before run', 'before save'])
@pytest.mark.parametrize('separate_request', [False, True])
async def test_a_new_guard_screening_a_stored_prompt_does_not_branch(
    store: ConversationStore, round_trip: str, separate_request: bool
) -> None:
    seen: list[str] = []

    def guard(prompt: str) -> GuardrailResult:
        seen.append(prompt)
        return GuardrailResult.allow()

    policy = InputGuardrail[object](guard=guard, id='policy')
    model = TestModel(custom_output_text='ok')
    history = [_lowered_request('rule', None if separate_request else 'first')]
    first = await Agent(model, capabilities=[policy]).run(
        'first' if separate_request else None, message_history=history
    )
    entries = await store.save(first)
    cid = first.conversation.conversation_id
    loaded = await store.load(cid)
    assert loaded is not None
    fork = await store.fork(cid)

    seen.clear()
    agent = Agent(model, capabilities=[policy, InputGuardrail(guard=guard, id='newguard')])
    result = await agent.run('second', conversation=_round_trip(loaded) if round_trip == 'before run' else loaded)
    assert seen.count('rule') == 1
    added = await store.save(_round_trip(result.conversation) if round_trip == 'before save' else result)

    record = await store.read_record(cid)
    assert record is not None and record.branches == []
    assert len(added) == 2 and added[0].parent_id == entries[-1].id
    reloaded = await store.load(cid)
    assert reloaded is not None
    assert len(reloaded.messages) == len(entries) + len(added)
    assert reloaded.messages[0].metadata == result.conversation.messages[0].metadata
    assert await store.load(fork.conversation_id) == fork
    after = await store.fork(cid)
    assert await store.load(after.conversation_id) == after

    seen.clear()
    await agent.run('third', conversation=reloaded)
    assert 'rule' not in seen


@pytest.mark.parametrize('edit', ['prompt', 'application metadata', 'framework metadata', 'truncate'])
async def test_screening_does_not_hide_a_history_edit(store: ConversationStore, edit: str) -> None:
    history = [_lowered_request('rule', 'first')]
    model = TestModel(custom_output_text='ok')
    first = await Agent(model).run(message_history=history)
    entries = await store.save(first)
    agent = Agent(model, capabilities=[InputGuardrail(guard=lambda prompt: True, id='policy')])
    continued = _round_trip((await agent.run('second', conversation=first.conversation)).conversation)
    request = continued.messages[0]
    assert isinstance(request, ModelRequest) and request.metadata is not None
    if edit == 'prompt':
        continued.messages[0] = replace(request, parts=[request.parts[0], UserPromptPart('edited')])
    elif edit == 'application metadata':
        request.metadata['project'] = 'edited'
    elif edit == 'framework metadata':
        request.metadata['__pydantic_ai__']['deferred_pause'] = True
    else:
        del continued.messages[1:]

    await store.save(continued)
    record = await store.read_record(continued.conversation_id)
    assert record is not None and record.branches == [entries[-1].id]
    assert await store.load(continued.conversation_id) == continued


@pytest.mark.parametrize(
    'scenario',
    ['queued_prompt', 'queued_lowered', 'external_tool_return', 'failed_run_retry', 'queued_settings'],
)
async def test_direct_continuation_with_unchanged_guard_does_not_branch(
    store: ConversationStore, scenario: str
) -> None:
    seen: list[str] = []

    def guard(prompt: str) -> GuardrailResult:
        seen.append(prompt)
        return GuardrailResult.allow()

    policy = InputGuardrail[object](guard=guard, id='policy')
    model = TestModel(custom_output_text='ok')
    agent = Agent(model, capabilities=[policy])

    first = await agent.run(message_history=[_lowered_request('rule', 'first')])
    await store.save(first)
    cid = first.conversation.conversation_id
    loaded = await store.load(cid)
    assert loaded is not None

    if scenario == 'queued_prompt':
        loaded.messages.append(ModelRequest(parts=[UserPromptPart('queued')]))
        await store.save(loaded)
        loaded2 = await store.load(cid)
        assert loaded2 is not None
        res = await agent.run(conversation=loaded2)
        expected_added = 1
    elif scenario == 'queued_lowered':
        loaded.messages.append(_lowered_request('queued rule', 'queued'))
        await store.save(loaded)
        loaded2 = await store.load(cid)
        assert loaded2 is not None
        res = await agent.run(conversation=loaded2)
        expected_added = 1
    elif scenario == 'external_tool_return':
        loaded.messages.extend(
            [
                ModelResponse(parts=[ToolCallPart('lookup', {'q': 'x'}, tool_call_id='call_1')]),
                ModelRequest(parts=[ToolReturnPart('lookup', 'found', tool_call_id='call_1')]),
            ]
        )
        await store.save(loaded)
        loaded2 = await store.load(cid)
        assert loaded2 is not None
        res = await agent.run(conversation=loaded2)
        expected_added = 1
    elif scenario == 'failed_run_retry':

        def call_lookup(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='call_retry')])

        tool_agent = Agent(FunctionModel(call_lookup), capabilities=[policy])

        @tool_agent.tool_plain
        def lookup() -> str:
            raise RuntimeError('transient failure')

        with capture_run_conversation() as captured:
            with pytest.raises(RuntimeError, match='transient failure'):
                await tool_agent.run('use tool', conversation=loaded)
        assert captured.conversation is not None
        await store.save(captured.conversation)
        loaded2 = await store.load(cid)
        assert loaded2 is not None
        res = await agent.run('retry', conversation=loaded2)
        expected_added = 2
    else:
        loaded.messages.append(ModelRequest(parts=[UserPromptPart('queued')]))
        await store.save(loaded)
        loaded2 = await store.load(cid)
        assert loaded2 is not None
        res = await agent.run(conversation=loaded2, instructions='be concise', model_settings={'thinking': 'low'})
        expected_added = 1

    added = await store.save(res)
    record = await store.read_record(cid)
    assert record is not None and record.branches == []
    assert len(added) == expected_added

    if scenario == 'queued_lowered':
        reloaded = await store.load(cid)
        assert reloaded is not None
        seen.clear()
        await agent.run('third', conversation=reloaded)
        assert 'rule' not in seen and 'queued rule' not in seen


class _CountingStore(InMemoryConversationStore):
    def __init__(self) -> None:
        super().__init__()
        self.history_reads = 0

    async def read_history(self, head_id: str | None, *, limit: int | None = None) -> list[ConversationEntry]:
        self.history_reads += 1
        return await super().read_history(head_id, limit=limit)


async def test_direct_save_with_unchanged_guard_does_not_read_history() -> None:
    store = _CountingStore()
    policy = InputGuardrail[object](guard=lambda prompt: GuardrailResult.allow(), id='policy')
    newguard = InputGuardrail[object](guard=lambda prompt: GuardrailResult.allow(), id='newguard')
    model = TestModel(custom_output_text='ok')
    agent = Agent(model, capabilities=[policy])

    first = await agent.run(message_history=[_lowered_request('rule', 'first')])
    await store.save(first)
    cid = first.conversation.conversation_id

    loaded = await store.load(cid)
    assert loaded is not None
    res = await agent.run('second', conversation=loaded)
    store.history_reads = 0
    await store.save(res)
    assert store.history_reads == 0

    # Queued prompt run directly with unchanged guard also performs zero history reads and zero branches.
    loaded2 = await store.load(cid)
    assert loaded2 is not None
    loaded2.messages.append(ModelRequest(parts=[UserPromptPart('queued')]))
    store.history_reads = 0
    await store.save(loaded2)
    assert store.history_reads == 0

    loaded3 = await store.load(cid)
    assert loaded3 is not None
    res2 = await agent.run(conversation=loaded3)
    store.history_reads = 0
    added = await store.save(res2)
    assert store.history_reads == 0
    assert len(added) == 1

    # Adding a new guard on a queued prompt persists the screening without branching or duplicating.
    loaded4 = await store.load(cid)
    assert loaded4 is not None
    loaded4.messages.append(ModelRequest(parts=[UserPromptPart('queued-2')]))
    await store.save(loaded4)
    loaded5 = await store.load(cid)
    assert loaded5 is not None
    res3 = await Agent(model, capabilities=[policy, newguard]).run(conversation=loaded5)
    added2 = await store.save(res3)
    assert len(added2) == 1
    record = await store.read_record(cid)
    assert record is not None and record.branches == []
    reloaded = await store.load(cid)
    assert reloaded is not None and set(_guard_record(reloaded.messages[0])) == {'policy', 'newguard'}

    # Continuing directly after the new guard was saved again needs zero history reads.
    res4 = await Agent(model, capabilities=[policy, newguard]).run('fourth', conversation=res3.conversation)
    store.history_reads = 0
    await store.save(res4)
    assert store.history_reads == 0


async def test_direct_continuation_with_repaired_dangling_call_and_new_guard(store: ConversationStore) -> None:
    conversation = Conversation(
        messages=[
            _lowered_request('rule', 'first'),
            ModelResponse(parts=[ToolCallPart('lookup', {}, tool_call_id='dangling')]),
            ModelResponse(parts=[TextPart('earlier')]),
        ]
    )
    entries = await store.save(conversation)
    loaded = await store.load(conversation.conversation_id)
    assert loaded is not None

    seen: list[str] = []

    def guard(prompt: str) -> GuardrailResult:
        seen.append(prompt)
        return GuardrailResult.allow()

    agent = Agent(TestModel(custom_output_text='ok'), capabilities=[InputGuardrail(guard=guard, id='policy')])
    result = await agent.run('next', conversation=loaded)
    await store.save(result)

    record = await store.read_record(conversation.conversation_id)
    assert record is not None and record.branches == []
    assert entries[0].id in record.input_guardrail_records
    reloaded = await store.load(conversation.conversation_id)
    assert reloaded is not None
    seen.clear()
    await agent.run('after', conversation=reloaded)
    assert 'rule' not in seen


@pytest.mark.parametrize('tamper', ['malformed_dict', 'wrong_key_length', 'forged_key', 'dropped_guard', 'non_lowered'])
async def test_malformed_or_dropped_guard_record_branches_without_erasing_policy(
    store: ConversationStore, tamper: str
) -> None:
    model = TestModel(custom_output_text='ok')
    policy = InputGuardrail[object](guard=lambda prompt: GuardrailResult.allow(), id='policy')
    if tamper == 'non_lowered':
        first = await Agent(model, capabilities=[policy]).run('plain')
    else:
        first = await Agent(model, capabilities=[policy]).run(message_history=[_lowered_request('rule', 'first')])
    entries = await store.save(first)
    cid = first.conversation.conversation_id

    loaded = await store.load(cid)
    assert loaded is not None
    tampered = _round_trip(loaded)
    req = tampered.messages[0]
    assert isinstance(req, ModelRequest)

    if tamper == 'malformed_dict':
        new_guard: Any = {'bogus': 'not_even_a_list'}
    elif tamper == 'wrong_key_length':
        new_guard = {'bogus': [['too', 'short']]}
    elif tamper == 'forged_key':
        new_guard = {**_guard_record(req), 'bogus': [['_CapabilityInstructionPart', 'x', '', 'deadbeef']]}
    elif tamper == 'dropped_guard':
        new_guard = {'other': _guard_record(req)['policy']}
    else:
        new_guard = {'policy': [['_CapabilityInstructionPart', 'x', '', 'deadbeef']]}

    tampered.messages[0] = replace(req, metadata={'__pydantic_ai__': {'input_guardrail': new_guard}})
    await store.save(tampered)

    record = await store.read_record(cid)
    assert record is not None
    assert record.branches == [entries[-1].id]
    assert record.input_guardrail_records == {}
    restored = await store.branch(cid, from_entry=entries[-1].id, expected_revision=record.revision)
    assert restored.messages == loaded.messages


async def test_malformed_stored_guard_record_is_ignored_on_read_fork_and_save() -> None:
    store = InMemoryConversationStore()
    policy = InputGuardrail[object](guard=lambda prompt: GuardrailResult.allow(), id='policy')
    first = await Agent(TestModel(custom_output_text='ok'), capabilities=[policy]).run(
        message_history=[_lowered_request('rule', 'first')]
    )
    entries = await store.save(first)
    cid = first.conversation.conversation_id

    # Simulate corrupted/unvalidated data in an existing in-memory ConversationRecord.
    store._records[cid].input_guardrail_records[entries[0].id] = cast(Any, {'bogus': 'not_a_list'})  # pyright: ignore[reportPrivateUsage]

    loaded = await store.load(cid)
    assert loaded is not None
    assert set(_guard_record(loaded.messages[0])) == {'policy'}

    forked = await store.fork(cid)
    fork_record = await store.read_record(forked.conversation_id)
    assert fork_record is not None and fork_record.input_guardrail_records == {}

    res = await Agent(TestModel(custom_output_text='ok'), capabilities=[policy]).run('second', conversation=loaded)
    await store.save(res)
    record = await store.read_record(cid)
    assert record is not None and record.input_guardrail_records == {}


@pytest.mark.parametrize('round_trip', [False, True])
async def test_merged_adjacent_lowered_requests_isolate_entry_screenings_and_do_not_alias(
    store: ConversationStore, round_trip: bool
) -> None:
    seen: list[str] = []

    def guard(prompt: str) -> GuardrailResult:
        seen.append(prompt)
        return GuardrailResult.allow()

    policy = InputGuardrail[object](guard=guard, id='policy')
    newguard = InputGuardrail[object](guard=guard, id='newguard')
    model = TestModel(custom_output_text='ok')

    # Save two adjacent requests with distinct lowered prompts before a response: entry0 screened by policy, entry1 unscreened.
    first_req = (
        await Agent(model, capabilities=[policy]).run(message_history=[_lowered_request('rule-one')])
    ).all_messages()[0]
    assert isinstance(first_req, ModelRequest)
    req1_screened = replace(first_req, run_id=None, conversation_id=None, timestamp=None)
    req2_unscreened = _lowered_request('rule-two', 'hi')
    conv = Conversation(messages=[req1_screened, req2_unscreened, ModelResponse(parts=[TextPart('prior')])])
    entries = await store.save(conv)
    cid = conv.conversation_id

    loaded = await store.load(cid)
    assert loaded is not None
    agent = Agent(model, capabilities=[policy, newguard])
    res = await agent.run('next', conversation=_round_trip(loaded) if round_trip else loaded)
    await store.save(_round_trip(res.conversation) if round_trip else res)

    record = await store.read_record(cid)
    assert record is not None and record.branches == []
    assert len(entries) == 3

    reloaded = await store.load(cid)
    assert reloaded is not None
    g0 = _guard_record(reloaded.messages[0])
    g1 = _guard_record(reloaded.messages[1])

    # Each entry carries only its own lowered prompt's screening key (1 key per guard, never cross-polluted).
    assert set(g0) == {'policy', 'newguard'}
    assert set(g1) == {'policy', 'newguard'}
    assert len(g0['policy']) == 1 and len(g0['newguard']) == 1
    assert len(g1['policy']) == 1 and len(g1['newguard']) == 1
    assert g0['policy'] != g1['policy']
    assert g0['newguard'] != g1['newguard']

    # Non-aliasing identity check: mutating entry0's dict/list never leaks into entry1 or stored state.
    assert g0 is not g1
    g0['policy'].append(['mutated', 'x', 'y', 'z'])
    assert len(g1['policy']) == 1
    reloaded_again = await store.load(cid)
    assert reloaded_again is not None
    assert len(_guard_record(reloaded_again.messages[0])['policy']) == 1

    # Partial fork(at=1) inherits only entry0's key, never rule-two's key.
    fork1 = await store.fork(cid, at=1)
    fork1_g0 = _guard_record(fork1.messages[0])
    assert fork1_g0 == _guard_record(reloaded_again.messages[0])
    assert len(fork1_g0['policy']) == 1 and len(fork1_g0['newguard']) == 1
    assert fork1_g0 is not _guard_record(reloaded_again.messages[0])

    seen.clear()
    await agent.run('follow-up on fork', conversation=fork1)
    assert 'rule-one' not in seen


async def test_non_dict_framework_metadata_is_not_overwritten_silently(store: ConversationStore) -> None:
    req = replace(_lowered_request('rule', 'first'), metadata={'__pydantic_ai__': 'custom-non-dict'})
    conv = Conversation(messages=[req])
    entries = await store.save(conv)
    loaded = await store.load(conv.conversation_id)
    assert loaded is not None

    policy = InputGuardrail[object](guard=lambda prompt: GuardrailResult.allow(), id='policy')
    res = await Agent(TestModel(custom_output_text='ok'), capabilities=[policy]).run(conversation=_round_trip(loaded))
    await store.save(_round_trip(res.conversation))

    record = await store.read_record(conv.conversation_id)
    assert record is not None
    assert record.branches == [entries[-1].id]
    assert record.input_guardrail_records == {}
    restored = await store.branch(conv.conversation_id, from_entry=entries[-1].id, expected_revision=record.revision)
    assert restored.messages[0].metadata == {'__pydantic_ai__': 'custom-non-dict'}
