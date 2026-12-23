"""Ordered public OMP history export, excluding private reasoning."""
from __future__ import annotations

import json
from pathlib import Path

from . import state as store


def private_block(block: dict) -> bool:
    kind = str(block.get('type', '')).lower()
    return (any(token in kind for token in ('thinking', 'reasoning', 'redacted', 'encrypted'))
            or block.get('channel') in {'analysis', 'summary'})


def public_events(entry: dict):
    """Allowlist model blocks; preserve public tool payloads, including their own keys."""
    if entry.get('type') != 'message':
        return
    message = entry.get('message', {})
    if not isinstance(message, dict) or private_block(message):
        return
    role = message.get('role')
    if role not in {'user', 'assistant', 'developer', 'toolResult', 'fileMention'}:
        return
    if role == 'fileMention':
        for file in message.get('files', []):
            if isinstance(file, dict) and isinstance(file.get('content'), str):
                yield {'role': role, 'type': 'text', 'path': file.get('path'),
                       'text': file['content'], 'skippedReason': file.get('skippedReason')}
        return
    content = message.get('content', [])
    if isinstance(content, str):
        content = [{'type': 'text', 'text': content}]
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, dict) or private_block(block):
            continue
        if block.get('type') == 'text' and isinstance(block.get('text'), str):
            event = {'role': role, 'type': 'text', 'text': block['text']}
        elif role == 'assistant' and block.get('type') == 'toolCall':
            event = {'role': role, 'type': 'toolCall', 'id': block.get('id'),
                     'name': block.get('name'), 'arguments': block.get('arguments', {})}
        elif role == 'toolResult' and block.get('type') in {'image', 'image_url'}:
            event = {'role': role, 'type': block['type'], 'content': block}
        else:
            continue
        if role == 'toolResult':
            event.update(toolCallId=message.get('toolCallId'), toolName=message.get('toolName'),
                         isError=bool(message.get('isError', False)))
        yield event
    if role == 'toolResult' and 'details' in message:
        yield {'role': role, 'type': 'details', 'toolCallId': message.get('toolCallId'),
               'toolName': message.get('toolName'), 'details': message['details']}


def export_conversation(work: Path) -> list[str]:
    """Export ordered public entries. Native journals stay in the private history tree.

    Schema: https://github.com/can1357/oh-my-pi/blob/main/docs/session.md
    Unknown metadata/compaction/replay entries are deliberately not published.
    """
    warnings = []
    sessions = {}
    for path in sorted((work / 'history' / 'sessions').rglob('*.jsonl')):
        session_id = None
        try:
            store.contained(work, str(path))
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(entry, dict) and entry.get('type') == 'session':
                        session_id = entry.get('id')
                        break
        except (OSError, ValueError, store.RunnerError) as exc:
            warnings.append(f'Unreadable native journal {path.name}: {exc}')
            continue
        if isinstance(session_id, str) and session_id:
            if session_id in sessions:
                warnings.append(f'Duplicate native session ID: {session_id}')
            sessions[session_id] = path

    # Durable research admissions identify sessions even when a worker never writes
    # its terminal receipt. Such histories remain publishable but explicitly incomplete.
    registered = {}
    if (work / 'state.json').is_file():
        try:
            saved = store.load_json(work / 'state.json')
            for turn in saved.get('turns', []) if isinstance(saved, dict) else []:
                if (isinstance(turn, dict) and isinstance(turn.get('id'), str)
                        and Path(turn['id']).name == turn['id']
                        and turn['id'] not in {'.', '..'}
                        and isinstance(turn.get('session_id'), str)):
                    registered[turn['id']] = turn['session_id']
        except (OSError, ValueError, store.RunnerError) as exc:
            warnings.append(f'Cannot read admitted session identities: {exc}')
    turns = {turn.name: turn for turn in (work / 'history' / 'turns').iterdir() if turn.is_dir()}
    turns.update({identifier: work / 'history' / 'turns' / identifier for identifier in registered})
    json_path = work / 'conversation.jsonl'
    md_path = work / 'conversation.md'
    json_tmp = json_path.with_suffix('.jsonl.tmp')
    md_tmp = md_path.with_suffix('.md.tmp')
    count = 0
    with json_tmp.open('w', encoding='utf-8') as journal, md_tmp.open('w', encoding='utf-8') as markdown:
        markdown.write('# Public conversation and tool history\n\n'
                       'Ordered persisted public messages; private reasoning/replay metadata omitted. '
                       'Native persistence may truncate large tool outputs; inspect referenced artifacts.\n\n')
        for identifier, turn in sorted(turns.items()):
            session_id = registered.get(identifier)
            try:
                store.contained(work, str(turn / 'invocation.json'))
                invocation = store.load_json(turn / 'invocation.json')
                observed = invocation.get('session_id') if isinstance(invocation, dict) else None
                if not isinstance(observed, str) or not observed:
                    raise ValueError('Missing session identity')
                if session_id is not None and session_id != observed:
                    raise ValueError('Receipt session differs from durable admission')
                session_id = observed
            except (OSError, ValueError, store.RunnerError) as exc:
                warnings.append(f'Missing or invalid invocation receipt for turn {identifier}: {exc}')
            path = sessions.get(session_id)
            if path is None:
                warnings.append(f'Native session missing for turn {identifier}')
                continue
            markdown.write(f'## Turn {identifier} / {session_id}\n\n')
            previous_count = count
            try:
                with path.open(encoding='utf-8') as stream:
                    for line_number, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        try:
                            entry = json.loads(line)
                        except ValueError:
                            warnings.append(f'Malformed native journal: turn {identifier}, line {line_number}')
                            continue
                        if not isinstance(entry, dict):
                            warnings.append(f'Invalid native journal record: turn {identifier}, line {line_number}')
                            continue
                        for event in public_events(entry):
                            count += 1
                            event.update(sequence=count, turn=identifier, session_id=session_id,
                                         entry_id=entry.get('id'), timestamp=entry.get('timestamp'))
                            journal.write(json.dumps(event, ensure_ascii=False) + '\n')
                            markdown.write(f'### {count}. {event["role"]}: {event["type"]}\n\n')
                            text = event.get('text')
                            if text is not None:
                                markdown.write('\n'.join('    ' + part for part in text.split('\n')) + '\n\n')
                            else:
                                markdown.write('\n'.join('    ' + part for part in store.json_text(event).splitlines()) + '\n\n')
            except (OSError, ValueError) as exc:
                warnings.append(f'Unreadable native journal for turn {identifier}: {exc}')
            if count == previous_count:
                warnings.append(f'No public messages persisted for turn {identifier}')
        if not count:
            warnings.append('No public conversation persisted')
        if warnings:
            markdown.write('## Export warnings\n\n' + '\n'.join('- ' + warning for warning in warnings) + '\n')
    json_tmp.replace(json_path)
    md_tmp.replace(md_path)
    return warnings


