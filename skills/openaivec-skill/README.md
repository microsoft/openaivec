# Business bulk-processing skill

Portable [Agent Skills](https://agentskills.io/) guidance for applying
openaivec to large file sets and table columns. Business users describe a
result, choose from plain-language options, review a small preview, and
approve the full run. The assistant handles code and processing settings.
Excel, CSV, Parquet, JSON, and supported relational sources remain in the
user's vocabulary; the vectorized execution layer stays in the background.

The Skill is MIT-licensed OSS maintained in `microsoft/openaivec`. Repository
hosting does not imply vendor certification, endorsement, or commercial
support.

**No explicit invocation is required.** Requests involving large free-text
tables or document folders, and suitable opportunities discovered during
authorized inspection, activate this guidance. Text classification,
extraction, summaries, and translation are core bulk workloads.

The skill covers:

- batched text and structured Responses;
- extraction, prepared tasks, embeddings, and similarity search;
- Excel, CSV/TSV, Parquet, JSON, and supported relational input/output;
- informed, user-approved setup of a signed Excel-reading component when
  it is not already available;
- read-only defaults and explicit gates for create, append, update, overwrite,
  and delete operations;
- local files plus openaivec-supported multimodal inputs;
- intelligent missing-value fill with measured few-shot example selection;
- deterministic DuckDB shaping and cross-tabs around materialized AI results,
  with a business-semantics clarification gate;
- adaptive text batching, global duplicate reuse, stable result restoration,
  accepted-pilot reuse, and progress checkpoints for long-running work;
- an assistant-only in-memory runner with explicit pilot/full-run gates and
  ordered restoration across checkpoints;
- business scenarios for customer support, product catalogs, documents,
  localization, incident reports, CRM notes, and semantic search;
- conversational recovery for OpenAI, Azure OpenAI, Entra ID, and Fabric
  authentication failures.

It intentionally does not route for standalone generic ETL, unsupported
database connectors, cloud resource provisioning, workbook formatting,
unsupported file parsing, or AI SDKs other than openaivec. Once an
interpretive workload routes here, basic deterministic shaping and aggregation
may be used internally around the materialized AI result.

## Business user experience

The assistant should keep implementation details in the background and:

1. compare the installed Skill version with the latest stable
   `openaivec-skill-vX.Y.Z` GitHub Release before opening business data;
2. restate the business outcome, source, fields, and requested destination;
3. ask one plain-language question at a time when a column meaning is unclear;
4. show which data may leave the environment, the unique workload, and the
   limits of any cost estimate;
5. run a small structured preview and agree on acceptance checks;
6. process duplicate inputs once while restoring every source row;
7. report regular checkpoints during long work; and
8. return validated counts, unresolved items, and a human-review-ready result
   without silently changing the source.

## Getting started

- [Getting-started guide](GETTING_STARTED.md)
- [Release notes and installation prompts](RELEASE_NOTES.md)

Start with the short installation and ordinary-language task prompts. The
no-command-line guide also provides installation variants for GitHub
Copilot, Claude Code, Codex, Cursor, and managed Gemini environments. It then
walks business users through readiness checks and high-volume extraction
examples for customer feedback, support tickets, document folders, contracts,
sales notes, and quality reports.

## Business-user installation

Ask the selected assistant to install the Skill for the current project:

```text
Install the MIT-licensed openaivec-skill from the microsoft/openaivec GitHub
repository for this project only. First select the highest stable upstream
GitHub Release whose tag matches openaivec-skill-vX.Y.Z, excluding drafts and
prereleases, and report its publication date. Preview it and explain the files
and scope before changing anything. Pin preview and installation to that
exact Skill release tag. Ask for my approval before installation.
Do not open business data, install processing software, configure credentials,
or make an AI request during this bootstrap step. After approval, use this
harness's supported Agent Skills mechanism, verify the source, version, and
project scope, and tell me whether I need to start a new chat. Do not ask me
to run command-line commands; prepare an administrator handoff if direct
installation is unavailable.
```

See the [getting-started guide](GETTING_STARTED.md) for a prompt tailored to
each supported harness and for the post-installation verification prompt.

## Administrator and automation installation

Administrators and automated environments can preview and install through the
GitHub CLI:

```bash
gh skill preview microsoft/openaivec openaivec-skill@openaivec-skill-v2.0.0
gh skill install microsoft/openaivec openaivec-skill \
  --pin openaivec-skill-v2.0.0 \
  --agent github-copilot \
  --scope project
```

Pin the exact stable Skill tag selected from upstream Releases. Do not use an
unversioned install: this repository also publishes Python-library releases.
The commands above are for administrators, not steps a business user must run.

To validate and install a local checkout:

```bash
gh skill publish --dry-run
gh skill install . openaivec-skill --from-local --agent github-copilot
```

## Use

Every invocation starts by comparing the installed `metadata.version` with the
highest stable upstream GitHub Release tagged
`openaivec-skill-vX.Y.Z`. Drafts, prereleases, unrelated package releases, and
untagged branch content are excluded. The harness reports both versions and
the publication date. It never updates automatically or claims the Skill is
current when GitHub cannot be checked.

The harness should load the skill automatically for requests such as:

> Classify the `review_text` column in all Parquet files under `data/reviews/`
> with OpenAI, preserve each source row, and write one result Parquet file.

It should also activate when the user names only the business operation and
source, for example:

> Read the comments from this Excel workbook, identify sentiment and themes,
> and write a new CSV without changing the workbook.

Explicit `/openaivec-skill` invocation is optional where supported, never a
prerequisite. The harness should also recognize large free-text tables or
many documents found during already-authorized source inspection and offer
an appropriate business outcome without starting a billable run.

See [guided experience](references/guided-experience.md) for the native-choice
conversation contract and [performance and execution](references/performance-and-execution.md)
for internal profiles, accepted-pilot reuse, and the executable bulk runner.

See [business scenarios](references/business-scenarios.md) for the scenario
catalog and runnable examples.

See [safe data I/O](references/safe-data-io.md) for supported-source
boundaries and mandatory authorization gates for persistent writes.

See [Excel support setup](references/excel-setup.md) for the plain-language
impact explanation, user choices, and consent-gated installation command.

See [intelligent fill](references/intelligent-fill.md) for the required
holdout evaluation used to choose the few-shot example count before imputing a
missing column.

See [data shaping and cross-tabs](references/data-shaping-and-crosstabs.md) for
local cleaning, joins, grouped summaries, pivot tables, denominator checks,
and one-question-at-a-time clarification of ambiguous business meanings.

## Maintainer release

Validate from the repository root:

```bash
gh skill publish --dry-run
```

After updating `metadata.version` in `SKILL.md` and merging to `main`, create a
matching tag on that exact commit. The following example uses version 2.0.0.

```bash
git switch main
git pull --ff-only
git tag openaivec-skill-v2.0.0
git push origin openaivec-skill-v2.0.0
```

The `Publish Agent Skill` workflow validates the Agent Skills specification,
checks that the tag and frontmatter versions match, builds `.tar.gz` and `.zip`
packages with SHA-256 checksums, verifies a local harness installation, and
creates the GitHub Release. Rerunning a completed release is safe when all
expected assets already exist; an incomplete existing release fails without
overwriting assets.

Update `RELEASE_NOTES.md` with the matching version and business-user
installation prompts before tagging. The workflow publishes that curated
document as the Release body rather than relying on generated commit notes.

The skill-specific tag deliberately does not match this repository's
`v*.*.*` PyPI release trigger.

## License

The portable skill package includes its own [MIT license](LICENSE).
