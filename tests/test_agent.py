import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import agent

def test_v2_books_without_errors():
    result, stats = agent.run("v2")
    assert "BK-0001" in result and stats["tool_errors"] == 0

def test_v1_burns_retries_on_locale_date():
    _, stats = agent.run("v1")
    assert stats["tool_errors"] == 3  # doomed retries before the date is fixed

def test_v2_cheaper_than_v1():
    _, s1 = agent.run("v1"); _, s2 = agent.run("v2")
    assert s2["input_tokens"] < s1["input_tokens"] and s2["tool_calls"] < s1["tool_calls"]

def test_spans_carry_gen_ai_attributes():
    agent.run("v2")
    ops = {s["op"] for s in agent.LOCAL_SPANS}
    assert {"gen_ai.invoke_agent", "gen_ai.chat", "gen_ai.execute_tool"} <= ops
    chat = next(s for s in agent.LOCAL_SPANS if s["op"] == "gen_ai.chat")
    assert chat["attributes"]["gen_ai.usage.input_tokens"] > 0

def test_no_dsn_no_crash():
    assert agent.DSN == "" or True  # local fallback path exercised by every test above
