# Task definitions

850 distinct task instructions from 425 instruction pairs, grouped by domain.
Each definition appears once: the benchmark's 1,373 instruction–trajectory items
reuse these instructions with different recorded executions.

| CSV | Definitions | Instruction pairs |
|---|---:|---:|
| [creativity.csv](creativity.csv) | 138 | 69 |
| [data_science.csv](data_science.csv) | 140 | 70 |
| [development.csv](development.csv) | 144 | 72 |
| [education.csv](education.csv) | 136 | 68 |
| [general.csv](general.csv) | 148 | 74 |
| [productivity.csv](productivity.csv) | 144 | 72 |
| **Total** | **850** | **425** |

## Columns

| Column | Meaning |
|---|---|
| `task_id` | Stable definition ID: `task-` followed by the first 24 hexadecimal characters of SHA-256 over `instruction_pair_id + "\n" + instruction` encoded as UTF-8. This is not a trajectory ID. |
| `instruction_pair_id` | Shared ID for the two related instructions in a pair. |
| `instruction` | Task instruction, with any embedded credentials replaced by placeholders. |
| `domain` | Task domain. |
| `os` | `windows`, `macos`, or `linux`; empty when not recorded (8 definitions). |
| `applications` | JSON array of application names within the CSV field. |
| `credentials_redacted` | `true` if embedded credentials were replaced; otherwise `false`. |

Files are UTF-8 CSV with a header. Instructions preserve their source text except
for credential redactions in 15 definitions. Supply your own values for
`<LOGIN_USERNAME_N>` and `<TASK_PASSWORD_N>`; repeated values within a pair use
the same placeholder. Password-protection and other task requirements remain.

This folder does not contain recordings, screenshots, videos, action logs,
judgment labels, model outputs, or initial task assets. Files and accounts
mentioned by an instruction are not supplied here. Task definitions do not have
positive/negative labels: those labels apply to an instruction paired with a
particular recorded execution.

## License and copyright

Copyright © 2026 ServiceNow, Inc. and AgentHorizon contributors.

The task definitions and associated metadata in this folder's CSV files are
licensed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The complete license text is in [LICENSE](LICENSE).

This notice applies **only to the task-definition CSVs in this folder**. It does
not license or change the terms of the repository's code or documentation, or
the full dataset, including recordings, screenshots, videos, action logs, labels,
and other assets distributed elsewhere.
