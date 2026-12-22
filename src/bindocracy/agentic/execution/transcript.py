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
        store.contained(work, str(path))
        session_id = None
        with path.open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if isinstance(entry, dict) and entry.get('type') == 'session':
                    session_id = entry.get('id')
                    break
        if session_id:
            if session_id in sessions:
                warnings.append(f'Duplicate native session ID: {session_id}')
            sessions[session_id] = path
    json_path = work / 'conversation.jsonl'
    md_path = work / 'conversation.md'
    json_tmp = json_path.with_suffix('.jsonl.tmp')
    md_tmp = md_path.with_suffix('.md.tmp')
    count = 0
    with json_tmp.open('w', encoding='utf-8') as journal, md_tmp.open('w', encoding='utf-8') as markdown:
        markdown.write('# Public conversation and tool history\n\n'
                       'Ordered persisted public messages; private reasoning/replay metadata omitted. '
                       'Native persistence may truncate large tool outputs; inspect referenced artifacts.\n\n')
        for turn in sorted((work / 'history' / 'turns').iterdir()):
            if not turn.is_dir():
                continue
            invocation = store.load_json(turn / 'invocation.json')
            session_id = invocation['session_id']
            path = sessions.get(session_id)
            if path is None:
                warnings.append(f'Native session missing for turn {turn.name}')
                continue
            markdown.write(f'## Turn {turn.name} / {session_id}\n\n')
            previous_count = count
            with path.open(encoding='utf-8') as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        warnings.append(f'Malformed native journal: turn {turn.name}, line {line_number}')
                        continue
                    if not isinstance(entry, dict):
                        warnings.append(f'Invalid native journal record: turn {turn.name}, line {line_number}')
                        continue
                    for event in public_events(entry):
                        count += 1
                        event.update(sequence=count, turn=turn.name, session_id=session_id,
                                     entry_id=entry.get('id'), timestamp=entry.get('timestamp'))
                        journal.write(json.dumps(event, ensure_ascii=False) + '\n')
                        markdown.write(f'### {count}. {event["role"]}: {event["type"]}\n\n')
                        text = event.get('text')
                        if text is not None:
                            markdown.write('\n'.join('    ' + part for part in text.split('\n')) + '\n\n')
                        else:
                            markdown.write('\n'.join('    ' + part for part in store.json_text(event).splitlines()) + '\n\n')
            if count == previous_count:
                warnings.append(f'No public messages persisted for turn {turn.name}')
        if not count:
            warnings.append('No public conversation persisted')
        if warnings:
            markdown.write('## Export warnings\n\n' + '\n'.join('- ' + warning for warning in warnings) + '\n')
    json_tmp.replace(json_path)
    md_tmp.replace(md_path)
    return warnings


