# FrontDesk Relay — traced with Sentry

A small bilingual (English/Chinese) front-desk booking agent, instrumented
with Sentry AI agent monitoring (`gen_ai.invoke_agent`, `gen_ai.chat`,
`gen_ai.execute_tool` spans). Submission for the
[Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02).

Two versions of the same agent: **v1** ships common agent bugs (retrying a
permanent argument error, re-sending the full transcript every turn),
**v2** has the fixes. Same correct booking — the traces show the difference:
tool errors 3 → 0, input tokens 220 → 77 (−65%), latency 0.214s → 0.062s.

## Run it

No API keys needed — the default model is a deterministic local mock planner.

```bash
pip install sentry-sdk   # optional; without a DSN, spans are recorded locally
SENTRY_DSN=<your-dsn> python3 agent.py
```

## Demo

42-second demo video: [`demo.mp4`](demo.mp4) — runs v1/v2 and shows the
real Sentry trace IDs.

## Screenshots

![AI Agents overview](screenshots/ai-agents-overview.png)
![v1 trace: 3 failed check_slots calls](screenshots/v1-trace.png)
![v2 trace: clean](screenshots/v2-trace.png)
![Models view](screenshots/models.png)
