# openaivec-skill 2.0.1 - Resume interrupted bulk processing

openaivec-skill is MIT-licensed open source. This update fixes progress
reporting and recovery when a bulk run stops partway through a checkpoint.
It requires Python 3.11 or later.

## What changes after an interruption

- In the same live session, the assistant can recover progress from saved
  results even if the interruption happened before the counter updated.
- A resumed run skips completed inputs, including those with a missing
  prediction. It preserves duplicate rows and the original row order.
- If the final table already exists after an interruption, the runner checks
  its contents against the saved results before reporting success.

Keep the session open. Review the pilot and approve the remaining work
before resuming. An unfinished request may already have incurred a charge.
The helper keeps its working tables in memory, so a process restart loses them.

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
