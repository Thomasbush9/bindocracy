# Apply the literature brief

Read request.json, your original research request, and the returned brief. Do not read the source documents yourself: this phase tests whether findings survive the handoff. Cite each applicable finding by its identifier. Keep all settings outside the allowed parameter pair unchanged.

Return exactly:

- schema_version: 1
- message_id: "proposal-001"
- from: "main"
- to: "supervisor"
- in_reply_to: "brief-001"
- fixture: the requested fixture identifier
- parameters: {"binder_length": chosen integer, "seed_base": chosen integer}
- evidence: exactly two objects, one per parameter: {"parameter": "binder_length" or "seed_base", "finding_id": corresponding identifier from the brief}
- rationale: concise public explanation of the configuration changes, how the supplied authority resolves illustrative defaults, and the limitations of this synthetic test

The controller maps the accepted length to protocol.binder_length and maps the accepted seed to both generation seed locations. It writes a non-submittable configuration fragment only. Do not add job, runtime, target, scorer or other configuration fields. An unsupported assumption should be acknowledged, not dressed up as scientific evidence.
