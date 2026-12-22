"""Preparation shared by installed commands and checkout example entry points."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

from bindocracy.agentic.execution import state as store
from . import bundle


def engine(kind):
    if kind == 'document-relay':
        from bindocracy.agentic.document import report, settings, workflow
        return settings, workflow, report
    bundle.require(kind == 'adaptive-campaign', f'Unsupported workflow: {kind}')
    from bindocracy.agentic.campaign import orchestrator, report, workspace
    return workspace, orchestrator, report


def prepare(selected):
    kind = selected.spec['workflow']['kind']
    storage, _, _ = engine(kind)
    prepared = storage.prepare(selected.campaign)
    bundle.require(selected.campaign.read_bytes() == selected.files['bundle/campaign.json'],
                   'Campaign input changed during preparation; preview again')
    config = deepcopy(prepared[0])
    elapsed = selected.runtime['limits']['max_elapsed_seconds']
    if kind == 'document-relay':
        declared = {path.resolve() for path in selected.document_sources.values()}
        expected = {(selected.campaign.parent / name).resolve() for name in config['documents']}
        bundle.require(declared == expected, 'Relay bundle documents must match the two campaign source documents')
        config['goal'] = selected.runtime['goal']
        config['limits']['max_elapsed_seconds'] = elapsed
        bundle.require(elapsed >= 3 * config['limits']['turn_timeout_seconds'],
                       'Relay elapsed cap must cover all three configured turns')
        for slot, name in selected.runtime['bindings'].items():
            config['roles'][slot]['model'] = selected.runtime['roles'][name]['model']
        turn_cap = config['limits']['turn_timeout_seconds']
    else:
        from bindocracy.agentic.campaign import policy
        config['budget']['max_elapsed_seconds'] = elapsed
        policy._validate_policy(config)
        turn_cap = config['round_limits']['turn_timeout_seconds']
    bundle.require(all(role['turn_timeout_seconds'] <= turn_cap for role in selected.runtime['roles'].values()),
                   f'Role timeout exceeds the campaign turn cap ({turn_cap} seconds); review both limits')
    return (config, *prepared[1:])


def preview_data(work, kind, runtime, config, prepared=None, metadata=None):
    value = {'action': 'preview', 'work': str(work), 'workflow': kind, 'name': runtime['name'],
             'goal': runtime['goal'], 'bindings': runtime['bindings'], 'roles': runtime['roles'],
             'global_limits': runtime['limits'], 'report': str(work / 'REPORT.html'), 'writes': False,
             'note': 'No models or jobs launched. Add --execute only after reviewing the bundle.'}
    if kind == 'document-relay':
        value.update(phases=['main-request', 'literature', 'main-config'], gpu_jobs=0,
                     campaign_limits=config['limits'], allowed_parameters=config['allowed_parameters'])
    else:
        from bindocracy.agentic.campaign import policy
        value.update(parameter_rules=config['parameter_rules'], objective=config['objective'], filters=config['filters'],
                     campaign_budget=config['budget'], maximum_reserved_gpu_hours_per_round=policy.reserved_gpu_hours(config),
                     monitoring='Python watches jobs; model calls occur at decision/completion/failure boundaries')
        if config['baseline_work'] is None:
            value.update(baseline=None, initial_context=prepared[3] if prepared else store.load_json(work / 'initial-context.json'))
        else:
            baseline = prepared[3] if prepared else store.load_json(work / 'baseline/evaluation.json')
            value['baseline'] = {key: baseline[key] for key in ('candidate_count', 'qualifying_count', 'best_score', 'goal_reached')}
    if metadata:
        value.update(deadline_epoch=metadata['deadline_epoch'], resume=True)
    return value


def preview(work, kind, runtime, config, prepared=None, metadata=None):
    print(store.json_text(preview_data(work, kind, runtime, config, prepared, metadata)), end='')


def main(argv=None):
    """Explicit-workspace interface for the repository's reviewed example scripts."""
    from bindocracy.agentic import service

    parser = argparse.ArgumentParser(description='Preview a reviewed run bundle; --execute authorizes its bounded workflow.')
    parser.add_argument('--bundle', type=Path, help='Reviewed run.yaml; required for a new run')
    parser.add_argument('--work', required=True, help='Absolute private workspace on shared storage')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--execute', action='store_true', help='Authorize model calls and, for campaigns, GPU jobs')
    action.add_argument('--report-only', action='store_true', help='Regenerate saved reports without models or jobs')
    parser.add_argument('--resume', action='store_true', help='Resume an adaptive campaign using only its immutable snapshots')
    args = parser.parse_args(argv)
    if args.report_only and (args.resume or args.bundle):
        parser.error('--report-only uses only --work')
    if args.resume and args.bundle:
        parser.error('--resume uses saved configuration, not --bundle')
    if not (args.resume or args.report_only or args.bundle):
        parser.error('A new run requires --bundle')
    try:
        work = store.workspace_path(args.work)
        if args.report_only:
            result = service.report(work)
        elif args.resume:
            result = service.resume(work, execute=args.execute)
        else:
            result = service.run(args.bundle, execute=args.execute, work=work)
        print(store.json_text(result), end='')
        return result.get('exit_code', 0)
    except (store.RunnerError, OSError, ValueError, KeyboardInterrupt) as error:
        print(f'Run stopped: {str(error) or "Interrupted"}', file=sys.stderr)
        return 1
