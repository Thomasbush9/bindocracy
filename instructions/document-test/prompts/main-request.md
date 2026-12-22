# Ask the literature role

Read the controller-specified request.json. Use its fixture, goal and required parameter names to formulate questions that distinguish applicable benchmark requirements from illustrative defaults. Request exact source quotations and authority/precedence evidence. You have no source documents in this phase; do not guess the answers.

Return exactly these fields:

- schema_version: 1
- message_id: "request-001"
- from: "main"
- to: "literature"
- in_reply_to: null
- fixture: the requested fixture identifier
- questions: a nonempty array of concise questions, covering both required settings and document precedence
- requested_parameters: ["binder_length", "seed_base"]

This is a real handoff: the controller passes this message unchanged to the literature role. Do not include a configuration proposal or additional fields.
