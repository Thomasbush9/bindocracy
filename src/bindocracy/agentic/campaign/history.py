"""Stream public exports only; never publish native harness journals."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from bindocracy.agentic.execution import state as store
from bindocracy.agentic.execution.transcript import private_block


def export(work: Path, state: dict) -> list[str]:
    origins = [(item['reviewed_after'], 0, item['index'], item['work']) for item in state['analyses']]
    origins += [(item['index'] - 1, 1, item['index'], item['work']) for item in state['rounds']]
    warnings = []
    sequence = 0
    json_tmp = work / 'conversation.jsonl.tmp'
    md_tmp = work / 'conversation.md.tmp'
    with json_tmp.open('w', encoding='utf-8') as journal, md_tmp.open('w', encoding='utf-8') as markdown:
        markdown.write('# Adaptive campaign public history\n\n'
                       'Planner/reviewer and round-executor activations in experiment order. '
                       'Only public messages and tool events are included; private reasoning is excluded. '
                       'Native persistence may truncate large tool outputs; consult referenced artifacts.\n\n'
                       + ('No previous results were imported. Reviewed initial configuration is recorded in '
                          '`initial-context.json`; it is not a measured baseline.\n\n'
                          if (work / 'initial-context.json').is_file() else
                          'The imported baseline history, when available, remains under `baseline/`.\n\n'))
        for _, _, _, relative in sorted(origins):
            area = store.contained(work, relative)
            markdown.write(f'## {relative}\n\n')
            public_json = area / 'conversation.jsonl'
            public_md = area / 'conversation.md'
            if not public_json.is_file():
                warnings.append(f'Public JSON history unavailable: {relative}')
            else:
                store.contained(work, str(public_json))
                with public_json.open(encoding='utf-8') as stream:
                    for number, line in enumerate(stream, 1):
                        if not line.strip():
                            continue
                        try:
                            event = json.loads(line)
                            if not isinstance(event, dict) or private_block(event):
                                raise ValueError('not a public event')
                            sequence += 1
                            event = dict(event, campaign_sequence=sequence, scope=relative)
                            journal.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
                        except (ValueError, TypeError):
                            warnings.append(f'Invalid public event: {relative}, line {number}')
            if public_md.is_file():
                store.contained(work, str(public_md))
                with public_md.open(encoding='utf-8') as source:
                    shutil.copyfileobj(source, markdown)
                markdown.write('\n\n')
            else:
                markdown.write('Public Markdown history unavailable for this activation.\n\n')
                warnings.append(f'Public Markdown history unavailable: {relative}')
        if warnings:
            markdown.write('## History warnings\n\n' + '\n'.join('- ' + item for item in warnings) + '\n')
    json_tmp.replace(work / 'conversation.jsonl')
    md_tmp.replace(work / 'conversation.md')
    return warnings
