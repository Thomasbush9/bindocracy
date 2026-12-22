"""Three bounded read-only agent activations; no scientific executor is imported or called."""
from __future__ import annotations

import json
from pathlib import Path
import time

from bindocracy.agentic.execution import harness, transcript
from bindocracy.agentic.execution import state as store
from . import evaluation, history, report, settings


def _events(area: Path) -> list[dict]:
    with (area / 'conversation.jsonl').open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _answer(events: list[dict]) -> dict:
    assistant = [event for event in events if event.get('role') == 'assistant']
    settings.require(bool(assistant), 'No public assistant response was persisted')
    last = assistant[-1].get('entry_id')
    final = [event for event in assistant if event.get('entry_id') == last]
    settings.require(all(event.get('type') == 'text' for event in final), 'Last assistant message is not a final text answer')
    text = ''.join(event['text'] for event in final)
    settings.require(len(text) <= 65536, 'Final structured answer exceeds 64 KiB')
    try:
        value = json.loads(text)
    except ValueError as error:
        raise store.RunnerError('Final public answer must be one JSON object, without fences or commentary') from error
    settings.require(isinstance(value, dict), 'Final answer must be a JSON object')
    return value


def _phase(work: Path, config: dict, metadata: dict, state: dict, descriptor: int,
           name: str, role: str, message_name: str, audits: dict) -> dict:
    settings.require(len(state['phases']) < config['limits']['max_agent_calls'], 'Agent-call budget exhausted')
    settings.require(time.time() < metadata['deadline_epoch'], 'Original test deadline reached')
    area = work / 'phases' / name
    for directory in ('instructions', 'history/turns', 'history/sessions', 'inbox'):
        (area / directory).mkdir(mode=0o700, parents=True, exist_ok=True)
    role_path = area / 'instructions/ROLE.md'
    selected = settings.roles.role(work, role)
    role_source = work / selected['prompt'] if selected is not None else work / 'roles' / (role + '.md')
    role_path.write_bytes(role_source.read_bytes())
    plan_path = area / 'instructions/PLAN.md'
    plan_path.write_bytes((work / 'prompts' / (name + '.md')).read_bytes())
    context_path = area / 'request.json'
    required = {str(context_path)}
    context = {'schema_version': 1, 'test_id': config['test_id'], 'phase': name, 'role': role,
               'fixture': config['fixture'], 'goal': config['goal'],
               'required_parameters': ['binder_length', 'seed_base'],
               'allowed_parameters': config['allowed_parameters'], 'incoming_messages': {},
               'execution': 'configuration-only; no jobs, no GPU, no protein generation or scoring'}
    if selected is not None:
        runtime = settings.roles.load(work)
        context.update(goal=runtime['goal'], role=runtime['bindings'][role])
    if name != 'main-request':
        incoming = ['request'] if name == 'literature' else ['request', 'brief']
        for message in incoming:
            destination = area / 'inbox' / (message + '.json')
            destination.write_bytes((work / 'messages' / (message + '.json')).read_bytes())
            context['incoming_messages'][message] = str(destination)
            required.add(str(destination))
    if role == 'literature':
        context['documents'] = {}
        for document in config['documents']:
            destination = area / 'inbox' / document
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            destination.write_bytes((work / 'inputs' / document).read_bytes())
            context['documents'][document] = str(destination)
            required.add(str(destination))
    else:
        context['template'] = store.load_json(work / 'inputs' / config['template'])
    context['allowed_inputs'] = sorted(required)
    store.atomic_json(context_path, context)
    for path in (role_path, plan_path, *(Path(path) for path in required)):
        path.chmod(0o400)
        metadata['sha256'][path.relative_to(work).as_posix()] = store.digest(path)
    store.atomic_json(work / 'run-metadata.json', metadata)
    phase = {'name': name, 'role': role, 'status': 'running', 'work': f'phases/{name}',
             'message_path': f'messages/{message_name}.json', 'started_at': store.stamp()}
    state['phases'].append(phase)
    state.update(status='running', reason=f'Waiting for {name}; no polling model or scientific jobs')
    store.atomic_json(work / 'run-state.json', state)
    state_hash = store.digest(work / 'run-state.json')
    facts = (f'Read {context_path} using your read tool, then every listed allowed input. '
             'Return exactly the public JSON object specified by your phase instructions. '
             'Only read is enabled; no file writes, shell, jobs, subagents or polling. '
             'Only listed absolute input paths are authorized; do not read parent directories or grading files. '
             f'Original test deadline: {store.stamp(metadata["deadline_epoch"])}.')
    turn_metadata = settings.roles.bind(
        work, role, dict(metadata, model=config['roles'][role]['model'], limits=config['limits']))
    record = harness.invoke(area, turn_metadata, descriptor, {'kind': 'document-relay', 'phase': name, 'role': role},
                            tools='read', facts=facts)
    phase['finished_at'] = store.stamp()
    warnings = transcript.export_conversation(area)
    events = _events(area)
    audit = evaluation.audit_reads(events, required)
    audit['required_paths'] = sorted(required)
    missing = required - set(audit['read_paths'])
    audit['violations'].extend('Required input not successfully read: ' + path for path in sorted(missing))
    audit['passed'] = audit['passed'] and not missing
    audits[name] = audit
    store.atomic_json(work / 'read-audit.json', audits)
    phase['history_warnings'] = warnings
    settings.verify(work, metadata['sha256'])
    settings.require(store.digest(work / 'run-state.json') == state_hash, 'Supervisor-owned state changed during activation')
    settings.require(record['status'] == 'exited', f'{name} stopped: {record["status"]}; no automatic retry')
    settings.require(time.time() < metadata['deadline_epoch'], 'Original test deadline reached; response not accepted')
    settings.require(not warnings, 'Public history incomplete: ' + '; '.join(warnings))
    settings.require(audit['passed'], 'Input access audit failed: ' + '; '.join(audit['violations']))
    response = _answer(events)
    store.atomic_json(area / 'response.json', response)  # Preserve an invalid response for inspection too.
    response = evaluation.validate_message(name, response, config)
    destination = work / phase['message_path']
    store.atomic_json(destination, response)
    destination.chmod(0o400)
    metadata['sha256'][phase['message_path']] = store.digest(destination)
    store.atomic_json(work / 'run-metadata.json', metadata)
    phase['status'] = 'completed'
    store.atomic_json(work / 'run-state.json', state)
    return response


def finish(work: Path, state: dict, status: str, reason: str) -> int:
    state.update(status=status, reason=reason)
    if state['phases'] and state['phases'][-1]['status'] == 'running':
        state['phases'][-1].update(status='failed', reason=reason, finished_at=store.stamp())
    store.atomic_json(work / 'run-state.json', state)
    warnings = history.collect(work, state['phases'])
    warnings += [warning for phase in state['phases'] for warning in phase.get('history_warnings', [])]
    result = {'schema_version': 1, 'status': status, 'reason': reason, 'finished_at': store.stamp(),
              'agent_calls': len(state['phases']), 'gpu_jobs_submitted': 0, 'history_warnings': warnings}
    store.atomic_json(work / 'run-result.json', result)
    report.generate_report(work)
    return 0 if status == 'passed' else 1


def run(work: Path, metadata: dict, descriptor: int) -> int:
    config = store.load_json(work / 'config.json')
    state = store.load_json(work / 'run-state.json')
    audits = {}
    messages = {}
    try:
        settings.require(not state['phases'], 'This bounded test does not replay or resume agent activations')
        for name, role, message in settings.PHASES:
            settings.verify(work, metadata['sha256'])
            messages[message] = _phase(work, config, metadata, state, descriptor, name, role, message, audits)
        template = store.load_json(work / 'inputs' / config['template'])
        materialized = evaluation.materialize(template, messages['proposal'])
        store.atomic_json(work / 'generation-config.json', materialized)
        documents = {name: (work / 'inputs' / name).read_text(encoding='utf-8') for name in config['documents']}
        expectations = store.load_json(work / 'inputs' / config['expectations'])
        evaluation_config = dict(config, document_paths={name: str(work / 'phases/literature/inbox' / name)
                                                        for name in config['documents']})
        outcome = evaluation.evaluate(messages['request'], messages['brief'], messages['proposal'], materialized,
                                      config=evaluation_config, expectations=expectations, documents=documents,
                                      audits=audits, template=template)
        store.atomic_json(work / 'evaluation.json', outcome)
        return finish(work, state, outcome['status'], 'Deterministic document-to-configuration checks completed')
    except (store.RunnerError, OSError, ValueError, KeyboardInterrupt) as error:
        return finish(work, state, 'failed', str(error) or 'Test interrupted')
