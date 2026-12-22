"""Filesystem-only scorer admission checks; no model or scheduler execution."""
import pytest

from bindocracy.config.preflight import ConfigPreflightError
from bindocracy.tools.scorer.preflight import preflight_scorer, source_tree_digest


def test_native_preflight_requires_existing_scratch_parent(scorer_configs, write_design_set):
    general, model = scorer_configs
    model = model.model_copy(update={
        'design_set': write_design_set(['ACDEFGHIK']),
    })
    parent = model.runtime.scratch.parent
    parent.rmdir()
    with pytest.raises(ConfigPreflightError, match='scratch parent does not exist'):
        preflight_scorer(general, model)
    assert not parent.exists()
    parent.mkdir()
    assert preflight_scorer(general, model).n_designs == 1


def test_source_overlay_still_fingerprinted_at_scoring(scorer_configs, write_design_set, tmp_path):
    general, model = scorer_configs
    source = tmp_path / 'source'
    (source / 'mosaic').mkdir(parents=True)
    module = source / 'mosaic/__init__.py'
    module.write_text('raise RuntimeError("must not import model code")\n')
    model = model.model_copy(update={
        'design_set': write_design_set(['ACDEFGHIK']),
        'runtime': model.runtime.model_copy(update={'dev_source': source}),
    })
    before = preflight_scorer(general, model).dev_source_sha256
    assert before == source_tree_digest(source)
    module.write_text('raise RuntimeError("changed source, still never imported")\n')
    after = preflight_scorer(general, model).dev_source_sha256
    assert after == source_tree_digest(source) and after != before
    assert not list(source.rglob('__pycache__'))
