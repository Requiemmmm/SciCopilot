# Configs

Resource tables consumed by `pipeline/config.py` (`domain_resources`) and the
scientific verifier. Each domain maps scenario names to the operator / service
keywords that must appear (main configuration) or must not appear (distractor
configuration) in generated code.

| File | Domain | Role |
|---|---|---|
| `service_keywords_sci_exp.json` | `sci_exp` | Scientific-computing operator keywords per scenario |
| `provider_to_service_sci_exp.json` | `sci_exp` | Canonical operator name for each scenario |
| `service_keywords_sci_agent.json` | `sci_agent` | Agent SDK / MLOps tool keywords per scenario |
| `provider_to_service_sci_agent.json` | `sci_agent` | Canonical tool name for each scenario |
| `service_keywords_sci_rebuttal.json` | `sci_rebuttal` | Appendix text split keywords |
| `provider_to_service_sci_rebuttal.json` | `sci_rebuttal` | Appendix text canonical names |
| `service_keywords_code.json`, `provider_to_service_code.json` | `code` | Generic runtime defaults retained from the base pipeline |
| `service_keywords_text.json`, `provider_to_service_text.json` | `text` | Generic runtime defaults retained from the base pipeline |
| `*.template.json` | `default` | Schema templates |

The `sci_exp` tables drive both lexical satisfaction (`LSR`) and distractor
activation (`DAR`) computation, plus the anti-pattern auditor in
`pipeline/science_protocols.py`.
