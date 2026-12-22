"""Run one reviewed newline-count campaign; see README.md before invoking."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def command(args):
    result = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            text=True, check=True, timeout=90)
    return result.stdout.strip()


def cli(*args):
    return json.loads(command(['bindocracy', '--json', *args]))['result']


def agent(role, facts):
    instructions = (HERE / f'{role}.md').read_text()
    return command(['omp', '-p', '--no-tools', '--no-session', '--no-context-files',
                    '--no-rules', '--no-skills', '--system-prompt', instructions,
                    'Observation:\n' + json.dumps(facts)])


def run(work, approval):
    work = work.resolve()
    plan = work / 'plan' / 'plan.json'
    frozen = cli('campaign', 'show', plan)
    if not approval or approval != frozen['digest']:
        raise ValueError('approval does not match the reviewed plan')
    site = frozen['site']
    runs = frozen['runs']
    if len(runs) != 1:
        raise ValueError('expected one newline-count run')
    row = runs[0]
    facts = dict(matching_approval=True, name=row['name'], tool=row['tool'], tasks=row['tasks'],
                 worker_gpus=row['resources']['gpu'], controller_gpus=site['controller']['gpus'],
                 max_workers=site['max_workers'], max_total_gpus=site['max_total_gpus'])
    if (row['name'] != 'count-lf' or row['tool'] != 'function' or row['tasks'] != 1
            or facts['max_workers'] != 1 or any(facts[k] for k in
            ('worker_gpus', 'controller_gpus', 'max_total_gpus'))
            or Path(frozen['database']) != work / 'campaign.duckdb'):
        raise ValueError('not the reviewed one-task CPU fixture')

    # Exclusive creation: even an interrupted launch cannot be replayed by this loop.
    with (work / 'agent-loop.jsonl').open('x') as log:
        def record(event, **data):
            line = json.dumps({'event': event, **data})
            print(line, file=log, flush=True)
            print(line, flush=True)

        try:
            record('reviewed', plan=str(plan), digest=approval)
            if cli('campaign', 'status', plan)['state'] != 'planned':
                raise ValueError('expected a fresh, unsubmitted plan')
            decision = agent('PLAN', facts)
            record('launcher', decision=decision)
            if decision != 'SUBMIT':
                raise ValueError('launcher did not request submission')
            record('submit-requested')
            receipt = cli('campaign', 'submit', plan, '--approve', approval)
            record('submit-returned', receipt=receipt)

            deadline = time.monotonic() + 900
            previous = None
            while True:
                view = cli('campaign', 'status', plan)
                state = view['state']
                facts = {'state': state, 'verdict': 'unverified'}
                if state == 'completed':
                    result = cli('experiment', 'verify', work)
                    if not (result['run_id'] and result['status'] == 'succeeded'
                            and result['file_lf'] == 3):
                        raise ValueError('verification did not confirm the built-in CPU fixture')
                    facts.update(verdict='verified', receipt=result)
                if state != previous:
                    record('observation', **facts)
                    record('reporter', text=agent('STATUS', facts))
                    previous = state
                if state != 'active':
                    return 0 if facts['verdict'] == 'verified' else 1
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    record('monitor-ended', verdict='unverified', reason='poll deadline reached')
                    return 1
                time.sleep(min(30, remaining))
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            record('loop-error', reason=str(exc), action='inspect evidence; do not resubmit')
            return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='prepared manual CPU experiment directory')
    parser.add_argument('--approve', required=True, help='digest copied after human review')
    args = parser.parse_args()
    try:
        sys.exit(run(args.work, args.approve))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
