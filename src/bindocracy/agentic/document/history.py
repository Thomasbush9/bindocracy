"""Combine already-filtered public exports, never native journals."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from bindocracy.agentic.execution import state as store
from bindocracy.agentic.execution.transcript import private_block


def collect(work: Path, phases: list[dict]) -> list[str]:
    warnings = []
    json_path = work / 'conversation.jsonl.tmp'
    md_path = work / 'conversation.md.tmp'
    sequence = 0
    with json_path.open('w', encoding='utf-8') as journal, md_path.open('w', encoding='utf-8') as markdown:
        markdown.write('# Document relay: public conversation\n\n'
                       'Ordered main → literature → main activations. Private reasoning is excluded. '
                       'Native harness persistence can truncate tool outputs.\n\n')
        for phase in phases:
            area = store.contained(work, phase['work'])
            markdown.write(f'## {phase["name"]} ({phase["role"]})\n\n')
            source = store.contained(work, str(area / 'conversation.jsonl'))
            if source.is_file():
                with source.open(encoding='utf-8') as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        try:
                            event = json.loads(line)
                        except ValueError:
                            warnings.append(f'Malformed public event excluded: {phase["name"]}')
                            continue
                        if not isinstance(event, dict) or private_block(event):
                            warnings.append(f'Non-public/invalid event excluded: {phase["name"]}')
                            continue
                        sequence += 1
                        event.update(campaign_sequence=sequence, phase=phase['name'], agent_role=phase['role'])
                        journal.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
            else:
                warnings.append(f'Public JSON history unavailable: {phase["name"]}')
            source = store.contained(work, str(area / 'conversation.md'))
            if source.is_file():
                with source.open(encoding='utf-8') as stream:
                    shutil.copyfileobj(stream, markdown)
                markdown.write('\n\n')
            else:
                warnings.append(f'Public Markdown history unavailable: {phase["name"]}')
                markdown.write('Public history unavailable for this activation.\n\n')
        if warnings:
            markdown.write('## History warnings\n\n' + '\n'.join('- ' + item for item in warnings) + '\n')
    json_path.replace(work / 'conversation.jsonl')
    md_path.replace(work / 'conversation.md')
    return warnings
