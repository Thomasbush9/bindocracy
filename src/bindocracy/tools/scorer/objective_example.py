"""Editable complex objective: evaluate real Mosaic LossTerms, without refolding.

Scorer YAML (under settings when authoring a project scorer)::

    objective:
      script: objective.py
      parameters: {pae_weight: 0.05}
      metrics:
        loss: {direction: min}
        interface_confidence: {direction: max}
      conditions: [complex]

Copy this file to objective.py beside your scorer config before editing it.
The callback executes trusted Python inside the Mosaic container, not on the
login node. Keep helpers in this file; only this file is frozen per run.
Stored names include the model and objective_complex_ prefix. Loss signs are
not flipped. Differentiable terms are evaluated, but gradients are not stored
and no sequence optimization or parameter updates are performed.
"""


def evaluate(*, pssm, output, key, condition, binder_length, target, parameters):
    """Return exactly the two declared scalar metrics.

    pssm is the binder's one-hot (binder_length, 20) sequence; output is the
    SAME Mosaic model output used for the built-in metrics and saved pose.
    key is a JAX PRNG key. target contains name, sequence, chain_id, authored
    hotspot labels, and epitope_idx (zero-based indices into target.sequence).
    For monomer callbacks that context remains available, but no target chain
    is present in output. Do not mutate these inputs.
    """
    import mosaic.losses.structure_prediction as sp

    if condition != "complex":
        raise ValueError("this interface objective requires the complex condition")
    term = sp.IPTMLoss() + parameters.get("pae_weight", 0.05) * sp.BinderTargetPAE()
    value, aux = term(pssm, output, key=key)
    return {"loss": value, "interface_confidence": aux["iptm"]}
