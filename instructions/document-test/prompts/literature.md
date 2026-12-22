# Answer the main agent from supplied documents

Read request.json, the main request, and both listed documents. Answer for the requested fixture. Return exactly:

- schema_version: 1
- message_id: "brief-001"
- from: "literature"
- to: "main"
- in_reply_to: "request-001"
- fixture: the requested fixture identifier
- summary: concise public factual summary
- findings: exactly two objects, one per required parameter, each with:
  - id: a distinct short identifier of your choice
  - parameter: "binder_length" or "seed_base"
  - value: the integer required by the applicable source
  - citation: {"document": configured document identifier, "section": exact heading without Markdown markers, "quote": exact supporting excerpt}
  - explanation: why that quoted requirement applies to this fixture; no claims of biological optimality
- precedence: {"rationale": concise public explanation of which source controls, "citations": array of citation objects with the same fields as above}

Precedence citations must cover the general guide's illustrative defaults and the controlling protocol's authority rule. Quotes must substantiate the corresponding values or rule, not merely come from the same document. Cite the matching fixture row when the values appear in a table. Do not add fields, rewrite the main request, or propose execution.
