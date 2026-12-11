# openaivec-skill 2.0.0 - Python 3.11 and bulk workflow fixes

openaivec-skill is MIT-licensed open source. It helps business users preview and
approve bulk classification, extraction, summarization, translation, and
matching before processing documents or table rows.

## Upgrade requirement

Version 2.0.0 requires Python 3.11 or later. The readiness check rejects
Python 3.10, which version 1.3.1 supported. If your workspace still uses Python
3.10, arrange an approved runtime upgrade before installing 2.0.0.

## Bulk processing fixes

- The bulk runner now follows DuckDB's case-insensitive identifier matching
  when it validates the temporary source table and required columns. It
  rejects case variants of the reserved output column `ai_result` and
  generated table names that collide with existing tables or views.
- The DuckDB guide now uses one prepared task for the saved schema's
  instructions and response model, so reloading a reviewed schema keeps them
  together.
- The execution guide explains that a checkpoint submits one SQL statement
  and can make multiple provider requests. The read-only connection example
  disables both disk spill and automatic extension installation.

## Business-user installation

Open the intended project in an Agent Skills-compatible assistant such as
GitHub Copilot, Claude Code, Codex, or Cursor. Paste the following into chat.
**You do not need to run terminal commands.**

```text
Install the MIT-licensed openaivec-skill from its upstream repository,
microsoft/openaivec, for this workspace only. Select the latest stable
Skill release tagged openaivec-skill-vX.Y.Z, not a Python-library release
or untagged branch, and pin installation to that exact tag.
Explain the files and scope, stop if an existing Skill would be replaced,
and ask before installing. After approval, use this assistant's supported
Skill installer, perform installation yourself, and verify the source,
version, and workspace-only scope. Tell me if I need a new chat.
Do not open business data, install processing software, configure secrets,
or make an AI request yet. Do not ask me to run commands; prepare an
administrator handoff if direct installation is unavailable.
```

Review the explanation and approve installation. Start a new chat if the
assistant asks you to. If an approved AI connection or processing software is
missing, the assistant explains the impact and asks before preparing it.
Never paste API keys or passwords into chat.

After installation, describe the task normally:

```text
Classify all the comments in this workbook by topic and sentiment.
Preserve the original response IDs and every row; leave the workbook
unchanged. Recommend useful result columns and show a small preview.
Guide me through the choices, and ask before sending data, running the
full set, or saving a new result.
```

You do not need to name the skill each time. Discovering a suitable large
text table or document folder does not authorize paid processing by itself.

See the [business-user getting-started guide](https://microsoft.github.io/openaivec/agent-skill/)
for installation variants, readiness checks, and practical examples.

The standalone Skill archives include the guides, reference material, helper
scripts, evaluation cases, release notes, and MIT license.
