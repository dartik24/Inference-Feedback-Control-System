# Repository Agent Instructions

## Start Here

1. Read `.codex/PROJECT_MEMORY.md` before inspecting or changing the repository.
2. Check the working tree and preserve all user-owned changes. Do not clean, reset, overwrite, or include unrelated files.
3. Invoke every applicable Superpowers skill before acting. In particular:
   - brainstorm before creating features or changing behavior;
   - write a plan for multi-step work;
   - use systematic debugging for failures or unexpected behavior;
   - use test-driven development for features and bug fixes;
   - run verification-before-completion before claiming success.
4. Apply Ponytail to all code work: understand the real flow, then choose the first solution that holds—reuse existing code, prefer the standard library or native platform, avoid new dependencies, and make the smallest correct change.

Direct user instructions override this file. Applicable skills override general repository guidance when they do not conflict with the user's request.

## Working Rules

- This is a research robotics prototype. Treat robot motion, Nav2 goals, direct velocity commands, head scans, audio playback/recording, credentials, network services, and persistent map data as safety or runtime boundaries.
- Do not run hardware-affecting ROS commands unless the user explicitly requests execution and the expected robot environment is available.
- Preserve calibration and safety parameters. Do not replace measured hardware behavior with idealized constants.
- Trace publishers, subscribers, actions, services, threads, queues, and callbacks end to end before changing shared behavior.
- Do not add speculative abstractions, packaging, dependencies, compatibility layers, or refactors. Reuse repository patterns and touch the fewest files possible.
- Never commit secrets. The OpenAI key belongs in `OPENAI_API_KEY`; do not place credentials in source, prompts, logs, or project memory.
- Runtime-generated maps, scene graphs, model weights, audio, and Python caches are not source unless the user explicitly asks to version them.
- Run proportionate validation. Documentation-only work needs content and diff checks; Python changes need at least compilation plus the smallest relevant runnable check; robot behavior requires clearly reported hardware validation when available.
- Do not claim work is complete or passing without fresh verification evidence.

## Project Memory Maintenance

Treat `.codex/PROJECT_MEMORY.md` as the living source of durable repository facts.

Update it when work materially changes or verifies:

- architecture, active entry points, or component responsibilities;
- ROS topics, actions, services, frames, launch commands, or environment requirements;
- configuration contracts, persisted data, or external interfaces;
- confirmed operational behavior, important limitations, or resolved risks.

When updating memory:

- replace stale facts in place; do not append a chronological work journal;
- record only facts verified from source, configuration, Git history, or an observed run;
- distinguish source inspection from robot/hardware validation;
- keep commands exact and never store secrets or machine-specific credentials;
- update `Last verified` and `Verified against commit` after rechecking the document;
- keep transient task notes, speculative ideas, and generated-file inventories out of memory.

If a change does not affect durable project knowledge, leave the memory file alone.
