# Accrue plugin

One skill, `accrue-data-enrichment`, for building LLM enrichment pipelines with the [accrue](https://github.com/matt-house-e/accrue) Python library. Describe the job, such as "classify these 5,000 support tickets" or "pull the renewal date out of each contract", and the skill designs the fields, tries them on a few rows, tells you what the full run will cost, and writes a short script you can run again.

## What it contains

Markdown only: `SKILL.md` and five reference files. There are no hooks, servers or scripts, and the plugin itself sends nothing anywhere.

## What the pipelines it builds do

The scripts the skill writes call a model provider with your own API key, read from your environment. The rows you choose to enrich are sent to that provider (OpenAI, Anthropic or Google), or to a local model if you point it at one. The skill tells you before any paid call, and says so first when the data looks confidential. Optional web search steps fetch public web pages.

## Install

In Claude Code:

```
/plugin install accrue --marketplace matt-house-e/accrue
```

In any other agent, with Node.js:

```
npx skills add matt-house-e/accrue --skill accrue-data-enrichment
```

The library itself is installed separately. The skill checks for it and says how.

Full guide: [Using the accrue skill](https://matt-house-e.github.io/accrue/getting-started/claude-code-skill/). Licence: MIT.
