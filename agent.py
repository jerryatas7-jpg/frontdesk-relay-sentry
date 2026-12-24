#!/usr/bin/env python3
"""FrontDesk Relay — a bilingual booking agent traced with Sentry Agent Tracing.

Zero-dependency by default: a deterministic mock model plans tool calls, so
anyone can run it at zero cost and get identical traces. Set MODEL_API_URL /
MODEL_API_KEY / MODEL_NAME to swap in any OpenAI-compatible endpoint, and
SENTRY_DSN to send real gen_ai spans to Sentry. Without a DSN (or without
sentry-sdk installed) spans are recorded locally to trace-<mode>.json.
"""
import json, os, re, time, urllib.request
from contextlib import contextmanager

try:
    import sentry_sdk
except ImportError:  # local fallback, never crash
    sentry_sdk = None

DSN = os.environ.get("SENTRY_DSN", "")
MODEL = os.environ.get("MODEL_NAME", "mock-frontdesk-1")
PRICE_IN, PRICE_OUT = 0.15, 0.60  # USD per 1M tokens, illustrative small-model pricing

LOCAL_SPANS = []

@contextmanager
def span(name, op, **attrs):
    """One span API for both Sentry and the local recorder."""
    start = time.time()
    if sentry_sdk and DSN:
        with sentry_sdk.start_span(name=name, attributes={"sentry.op": op, **attrs}) as s:
            yield s
    else:
        rec = {"name": name, "op": op, "attributes": dict(attrs)}
        LOCAL_SPANS.append(rec)
        class _S:
            def set_attribute(self, k, v): rec["attributes"][k] = v
        yield _S()
        rec["duration_ms"] = round((time.time() - start) * 1000, 2)

def est_tokens(text): return max(1, len(text) // 4)

# ---------------- tools (deterministic, offline) ----------------
SLOTS = {"2026-12-22": ["09:00", "10:30", "14:00"], "2026-12-23": ["09:30", "11:00"]}
BOOKINGS = {}

def check_slots(date):
    if date not in SLOTS:
        raise ValueError(f"no schedule for {date!r} (expected YYYY-MM-DD within booking window)")
    return SLOTS[date]

def book_slot(date, time_, name):
    if time_ not in SLOTS.get(date, []):
        raise ValueError(f"slot {date} {time_} unavailable")
    ref = f"BK-{len(BOOKINGS)+1:04d}"
    BOOKINGS[ref] = {"date": date, "time": time_, "name": name}
    return ref

TOOLS = {"check_slots": check_slots, "book_slot": book_slot}

# ---------------- model (mock planner / OpenAI-compatible) ----------------
def mock_plan(goal, history):
    """Deterministic planner: extract date/time/name, emit one tool call per turn."""
    # planner emits the customer's locale format; the tool wants ISO — the bug the trace catches
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", goal)
    date = f"{m.group(3)}/{m.group(2)}/{m.group(1)}" if m else "22/12/2026"
    if "check_slots" not in history:
        return {"tool": "check_slots", "args": {"date": date}}
    if "book_slot" not in history:
        t = re.search(r"\b\d{2}:\d{2}\b", goal)
        return {"tool": "book_slot", "args": {"date": "2026-12-22", "time_": t.group(0) if t else "10:30", "name": "Xiaowei Liu"}}
    return {"final": f"Booked. Reference {list(BOOKINGS)[-1]} for 2026-12-22 10:30. / 已预约成功。"}

def call_model(prompt):
    url, key = os.environ.get("MODEL_API_URL"), os.environ.get("MODEL_API_KEY")
    if not (url and key):
        time.sleep(0.02)
        return mock_plan(prompt, prompt)
    req = urllib.request.Request(url, data=json.dumps(
        {"model": MODEL, "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["choices"][0]["message"]["content"]

# ---------------- agent loop: v1 (buggy) vs v2 (fixed) ----------------
def run(mode="v2", goal="Book a haircut on 2026-12-22 at 10:30 for Xiaowei Liu. 帮我预约。"):
    LOCAL_SPANS.clear(); BOOKINGS.clear()
    history, cache, stats = "", {}, {"model_calls": 0, "tool_calls": 0, "tool_errors": 0,
                                     "input_tokens": 0, "output_tokens": 0}
    t0 = time.time()
    with span(f"invoke_agent FrontDesk Relay {mode}", "gen_ai.invoke_agent",
              **{"gen_ai.agent.name": "FrontDesk Relay", "gen_ai.request.model": MODEL}) as root:
        for step in range(8):
            # v1 resends the whole transcript every turn; v2 sends goal + one-line facts
            prompt = goal + "\n" + history if mode == "v1" else goal + "\nFacts: " + "; ".join(
                l for l in history.splitlines() if l.startswith("OK"))
            with span(f"chat {MODEL}", "gen_ai.chat",
                      **{"gen_ai.operation.name": "chat", "gen_ai.request.model": MODEL,
                         "gen_ai.provider.name": "mock" if MODEL.startswith("mock") else "openai-compatible"}) as s:
                plan = call_model(prompt if mode == "v2" else goal + history)
                out = json.dumps(plan, ensure_ascii=False)
                s.set_attribute("gen_ai.usage.input_tokens", est_tokens(prompt))
                s.set_attribute("gen_ai.usage.output_tokens", est_tokens(out))
                stats["model_calls"] += 1
                stats["input_tokens"] += est_tokens(prompt); stats["output_tokens"] += est_tokens(out)
            if "final" in plan:
                root.set_attribute("gen_ai.agent.output", plan["final"])
                result = plan["final"]; break
            name, args = plan["tool"], plan["args"]
            # v2 fix 1: normalize/validate dates before the tool call
            if mode == "v2" and "date" in args:
                m = re.match(r"(\d{2})/(\d{2})/(\d{4})", str(args["date"]))
                if m: args["date"] = f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
            key = (name, json.dumps(args, sort_keys=True))
            if mode == "v2" and key in cache:  # v2 fix 2: tool-result cache
                with span(f"execute_tool {name} (cache hit)", "gen_ai.execute_tool",
                          **{"gen_ai.tool.name": name, "cache.hit": True}):
                    history += f"\nOK {name} cached {cache[key]}"
                continue
            attempt = 0
            while True:  # v1 retries a doomed call 3x; v2 fails fast after validation
                attempt += 1
                try:
                    with span(f"execute_tool {name}", "gen_ai.execute_tool",
                              **{"gen_ai.tool.name": name, "gen_ai.tool.call.arguments": json.dumps(args),
                                 "attempt": attempt}) as s:
                        res = TOOLS[name](**args)
                        s.set_attribute("gen_ai.tool.call.result", json.dumps(res, ensure_ascii=False))
                    stats["tool_calls"] += 1; cache[key] = res
                    history += f"\nOK {name} {res}"; break
                except Exception as e:
                    stats["tool_calls"] += 1; stats["tool_errors"] += 1
                    history += f"\nERR {name} attempt{attempt}: {e}"
                    if mode == "v2" or attempt >= 3:
                        if mode == "v1":  # after burning retries, v1 finally fixes the date
                            args = {**args, "date": "2026-12-22"}; attempt = 0; continue
                        raise
                    time.sleep(0.05 * attempt)
        stats["latency_s"] = round(time.time() - t0, 3)
        stats["cost_usd"] = round(stats["input_tokens"] / 1e6 * PRICE_IN +
                                  stats["output_tokens"] / 1e6 * PRICE_OUT, 6)
        for k, v in stats.items(): root.set_attribute(f"agent.{k}", v)
        stats["trace_id"] = getattr(root, "trace_id", None)
    if not DSN:
        with open(f"trace-{mode}.json", "w") as f: json.dump(LOCAL_SPANS, f, indent=1, ensure_ascii=False)
    return result, stats

if __name__ == "__main__":
    if sentry_sdk and DSN:
        sentry_sdk.init(dsn=DSN, traces_sample_rate=1.0,
                        debug=bool(os.environ.get("SENTRY_DEBUG")))
    for mode in ("v1", "v2"):
        if sentry_sdk and DSN:  # fresh trace per run
            with sentry_sdk.isolation_scope():
                sentry_sdk.new_trace()
                result, stats = run(mode)
        else:
            result, stats = run(mode)
        print(f"{mode}: {result}")
        print(f"   {stats}  spans={len(LOCAL_SPANS)}" + ("" if DSN else f"  -> trace-{mode}.json"))
    if DSN and sentry_sdk:
        sentry_sdk.flush(timeout=15)
        print("Flushed to Sentry: Dashboards -> AI Agents / Traces view.")
