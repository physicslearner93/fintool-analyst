"""Offline tests for the implemented logic (no OpenAI calls, no network).

A scripted fake LLM stands in for OpenAI so SQL generation, retries, routing and PII handling
can be checked deterministically. Run from starter_code/:  python -m pytest tests/test_custom_offline.py -q
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")


class ScriptedLLM:
    """Returns queued replies in order; records the prompts it received."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else "[]"


@pytest.fixture(autouse=True)
def project_cwd(monkeypatch):
    monkeypatch.chdir(ROOT)
    if not (ROOT / "data" / "financial.db").exists():
        pytest.skip("run python data/build_database.py first")


@pytest.fixture
def ftools():
    from helper_modules.function_tools import FunctionToolsManager
    m = FunctionToolsManager()
    tools = {t.metadata.name: t for t in m.create_function_tools()}
    return m, tools


def call(tool, **kw):
    return str(tool.call(**kw).content)


def test_schema_comes_from_live_database(ftools):
    m, _ = ftools
    assert "TABLE customers(" in m.db_schema and "account_balance" in m.db_schema
    assert "financial_metrics" not in m.db_schema   # the old hard-coded schema listed a table that does not exist


def test_sql_tool_formats_rows_and_columns(ftools):
    m, tools = ftools
    m.llm = ScriptedLLM(["```sql\nSELECT first_name, email FROM customers WHERE id = 1;\n```"])
    out = call(tools["database_query_tool"], query="first customer's email")
    assert out.startswith("SQL Query: SELECT first_name, email FROM customers WHERE id = 1")
    assert "{'first_name':" in out and out.rstrip().endswith("COLUMNS: ['first_name', 'email']")


def test_sql_tool_retries_with_error_context(ftools):
    m, tools = ftools
    m.llm = ScriptedLLM(["SELECT nope FROM customers", "SELECT COUNT(*) AS n FROM customers"])
    out = call(tools["database_query_tool"], query="how many customers")
    assert "{'n': 10}" in out
    assert "no such column" in m.llm.prompts[1].lower()   # second prompt carried the database error


def test_sql_tool_refuses_writes(ftools):
    m, tools = ftools
    m.llm = ScriptedLLM(["DROP TABLE customers"] * 3)
    out = call(tools["database_query_tool"], query="delete everything")
    assert "Only read-only SELECT" in out
    import sqlite3
    conn = sqlite3.connect(ROOT / "data" / "financial.db")
    assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 10
    conn.close()


def test_pii_masking_dict_rows(ftools):
    _, tools = ftools
    raw = ("SQL Query: SELECT ...\n\nDatabase Results (1 rows):\n"
           "{'first_name': 'John', 'email': 'john.smith@email.com', 'phone': '555-0101', 'shares': 50.0}\n"
           "COLUMNS: ['first_name', 'email', 'phone', 'shares']")
    out = call(tools["pii_protection_tool"], database_results=raw,
               column_names="['first_name', 'email', 'phone', 'shares']")
    assert "'first_name': '****'" in out and "'email': '***@email.com'" in out
    assert "'phone': '***-***-0101'" in out and "'shares': 50.0" in out
    assert "John" not in out and "john.smith" not in out
    assert "PII PROTECTION APPLIED" in out


def test_pii_masking_free_text(ftools):
    _, tools = ftools
    out = call(tools["pii_protection_tool"],
               database_results="Customer: John Doe, Email: john.doe@example.com, Phone: 555-1234",
               column_names="['customer_name', 'email', 'phone']")
    assert "John" not in out and "john.doe" not in out and "555-1234" not in out


def test_non_pii_results_pass_through(ftools):
    _, tools = ftools
    raw = "Database Results (1 rows):\n{'symbol': 'AAPL', 'total': 5}\nCOLUMNS: ['symbol', 'total']"
    assert call(tools["pii_protection_tool"], database_results=raw, column_names="['symbol', 'total']") == raw


def test_market_tool_falls_back_to_database_when_offline(ftools, monkeypatch):
    _, tools = ftools
    import requests
    import yfinance

    def no_network(*a, **k):
        raise requests.ConnectionError("offline")
    monkeypatch.setattr(requests, "get", no_network)
    monkeypatch.setattr(yfinance, "Ticker", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr("time.sleep", lambda s: None)
    out = call(tools["finance_market_search_tool"], query="Tesla price today")
    assert "TSLA" in out and "Last stored close in database" in out and "not real-time" in out
    assert "AAPL" not in out   # only the company in the question


def test_coordinator_masks_database_pii_automatically(ftools):
    from helper_modules.agent_coordinator import AgentCoordinator
    _, tools = ftools
    agent = AgentCoordinator()
    agent.function_tools = list(tools.values())
    raw = "Database Results (1 rows):\n{'id': 1, 'email': 'a@b.com'}\nCOLUMNS: ['id', 'email']"
    out = agent._check_and_apply_pii_protection("database_query_tool", raw)
    assert "a@b.com" not in out and "***@b.com" in out
    assert agent._check_and_apply_pii_protection("finance_market_search_tool", raw) == raw   # only DB results


def test_coordinator_fails_closed_without_pii_tool():
    from helper_modules.agent_coordinator import AgentCoordinator
    agent = AgentCoordinator()
    agent.function_tools = []
    raw = "Database Results (1 rows):\n{'email': 'a@b.com'}\nCOLUMNS: ['email']"
    out = agent._check_and_apply_pii_protection("database_query_tool", raw)
    assert "a@b.com" not in out and "withheld" in out


def test_routing_parses_llm_and_falls_back(ftools):
    from helper_modules.agent_coordinator import AgentCoordinator
    _, tools = ftools
    agent = AgentCoordinator()
    agent.function_tools = list(tools.values())
    names = [n for n, _, _ in agent._tool_catalog()]
    assert "pii_protection_tool" not in names            # applied automatically, never routed directly
    agent.llm = ScriptedLLM(["Tools: [0, 1]"])
    assert [e[0] for e in agent._intelligent_routing("customers and price")] == names[:2]
    agent.llm = ScriptedLLM(["I am not sure"])
    assert agent._intelligent_routing("x") == []
    assert [e[0] for e in agent._simple_routing("Which customers own shares and what is the current price?")] \
        == ["database_query_tool", "finance_market_search_tool"]


def test_name_alias_and_sql_literals_are_masked(ftools):
    """A customer name under an alias, or inside the SQL text, must not leak."""
    m, tools = ftools
    m.llm = ScriptedLLM(["SELECT first_name || ' ' || last_name AS name, email FROM customers "
                         "WHERE first_name = 'John' AND email LIKE '%john%'"])
    raw = call(tools["database_query_tool"], query="John's details")
    from helper_modules.agent_coordinator import AgentCoordinator
    agent = AgentCoordinator()
    agent.function_tools = list(tools.values())
    out = agent._check_and_apply_pii_protection("database_query_tool", raw)
    import sqlite3
    conn = sqlite3.connect(ROOT / "data" / "financial.db")
    first, last, email = conn.execute("SELECT first_name, last_name, email FROM customers WHERE first_name='John'").fetchone()
    conn.close()
    for secret in (first, last, email, f"'{first}'"):
        assert secret not in out, secret
    assert "PII PROTECTION APPLIED" in out


def test_aliased_customer_value_masked_even_without_pii_column(ftools):
    m, tools = ftools
    m.llm = ScriptedLLM(["SELECT last_name AS who, shares FROM customers c JOIN portfolio_holdings ph "
                         "ON c.id = ph.customer_id LIMIT 2"])
    raw = call(tools["database_query_tool"], query="holders")
    from helper_modules.agent_coordinator import AgentCoordinator
    agent = AgentCoordinator()
    agent.function_tools = list(tools.values())
    out = agent._check_and_apply_pii_protection("database_query_tool", raw)
    assert "'who': '****'" in out


def test_company_name_and_capacity_not_masked(ftools):
    _, tools = ftools
    raw = ("Database Results (1 rows):\n{'name': 'Apple Inc.', 'capacity': 200.0, 'email': 'x@y.com'}\n"
           "COLUMNS: ['name', 'capacity', 'email']")
    out = call(tools["pii_protection_tool"], database_results=raw, column_names="['name', 'capacity', 'email']")
    assert "'name': 'Apple Inc.'" in out and "'capacity': 200.0" in out and "'email': '***@y.com'" in out


def test_duplicate_columns_are_kept(ftools):
    m, tools = ftools
    m.llm = ScriptedLLM(["SELECT c.id, ph.id FROM customers c JOIN portfolio_holdings ph ON c.id = ph.customer_id LIMIT 1"])
    out = call(tools["database_query_tool"], query="ids")
    assert "'id':" in out and "'id_2':" in out and "COLUMNS: ['id', 'id_2']" in out


def test_daily_change_uses_previous_day_close(ftools, monkeypatch):
    _, tools = ftools
    import requests

    class Resp:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return {"chart": {"result": [{"meta": {"regularMarketPrice": 105.0, "chartPreviousClose": 90.0,
                                                    "regularMarketVolume": 1000, "currency": "USD"},
                                           "indicators": {"quote": [{"close": [92.0, 95.0, 100.0, 105.0]}]}}]}}
    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp())
    out = call(tools["finance_market_search_tool"], query="apple price")
    assert "+5.00 (+5.00%)" in out and "Prev close $100.00" in out


def test_route_query_falls_back_automatically(ftools):
    """If the LLM reply cannot be parsed, _route_query must still run the keyword-selected tools."""
    from helper_modules.agent_coordinator import AgentCoordinator
    m, tools = ftools
    agent = AgentCoordinator()
    agent.function_tools = list(tools.values())
    agent.document_tools = []
    agent.llm = ScriptedLLM(["no idea"])
    m.llm = ScriptedLLM(["SELECT COUNT(*) AS n FROM customers"])
    results = agent._route_query("How many customers hold shares?")
    assert [r[0] for r in results] == ["database_query_tool"] and "{'n': 10}" in results[0][2]
    assert agent.last_trace["route_source"] == "keyword fallback"


def _agent_with(tools):
    from helper_modules.agent_coordinator import AgentCoordinator
    agent = AgentCoordinator()
    agent.function_tools = list(tools.values())
    return agent


def test_failed_sql_does_not_leak_email(ftools):
    m, tools = ftools
    m.llm = ScriptedLLM(["SELECT nonexistent_column FROM customers WHERE email='reviewer-test@example.invalid'"] * 3)
    raw = call(tools["database_query_tool"], query="find that customer")
    out = _agent_with(tools)._check_and_apply_pii_protection("database_query_tool", raw)
    assert "Database error" in out and "reviewer-test@example.invalid" not in out


def test_unknown_name_literal_in_aggregate_is_masked(ftools):
    m, tools = ftools
    m.llm = ScriptedLLM(["SELECT COUNT(*) AS n FROM customers WHERE first_name = 'ZeldaNotInDb'"])
    raw = call(tools["database_query_tool"], query="count Zelda")
    out = _agent_with(tools)._check_and_apply_pii_protection("database_query_tool", raw)
    assert "ZeldaNotInDb" not in out and "{'n': 0}" in out


def test_duplicate_columns_do_not_collide_with_aliases(ftools):
    m, tools = ftools
    m.llm = ScriptedLLM(["SELECT c.id, ph.id, ph.customer_id AS id_2 FROM customers c JOIN portfolio_holdings ph "
                         "ON c.id = ph.customer_id WHERE ph.id = 2"])
    out = call(tools["database_query_tool"], query="ids")
    cols = out.rsplit("COLUMNS:", 1)[1].strip()
    import ast
    keys = ast.literal_eval(cols)
    assert len(keys) == len(set(keys)) == 3
    row = ast.literal_eval(next(l for l in out.splitlines() if l.startswith("{")))
    assert sorted(row.values()) == sorted([row[k] for k in keys]) and 2 in row.values()


def test_daily_change_with_missing_bar_uses_prior_session(ftools, monkeypatch):
    _, tools = ftools
    import requests
    day = 86400
    t0 = 1_700_000_000 - (1_700_000_000 % day) + 15 * 3600

    class Resp:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return {"chart": {"result": [{"meta": {"regularMarketPrice": 105.0, "chartPreviousClose": 90.0,
                                                    "regularMarketTime": t0 + 3 * day, "gmtoffset": 0},
                                           "timestamp": [t0, t0 + day, t0 + 2 * day, t0 + 3 * day],
                                           "indicators": {"quote": [{"close": [92.0, 95.0, 100.0, None],
                                                                     "volume": [1, 1, 1, None]}]}}]}}
    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp())
    out = call(tools["finance_market_search_tool"], query="apple")
    assert "+5.00 (+5.00%)" in out and "Prev close $100.00" in out


def test_company_names_survive_transformations(ftools):
    m, tools = ftools
    m.llm = ScriptedLLM(["SELECT UPPER(name) AS name FROM companies"])
    raw = call(tools["database_query_tool"], query="company names")
    out = _agent_with(tools)._check_and_apply_pii_protection("database_query_tool", raw)
    assert "APPLE INC" in out.upper() and "'name': '****'" not in out


def test_position_figures_are_computed_exactly(ftools):
    _, tools = ftools
    agent = _agent_with(tools)
    items = [("database_query_tool", "{'first_name': '****', 'shares': 150.0, 'purchase_price': 750.0}\n"
                                     "{'first_name': '****', 'shares': 40.0, 'purchase_price': 820.0}"),
             ("finance_market_search_tool", "TSLA: $380.14 ▼ -3.58 (-0.93%) | Prev close $383.72")]
    figures = agent._compute_position_figures(items)
    assert "-$55,479.00 (loss)" in figures and "-$17,594.40 (loss)" in figures


def test_required_tools_are_added_never_removed(ftools):
    """If the LLM forgets the market tool for a 'current price' question, routing adds it."""
    from helper_modules.agent_coordinator import AgentCoordinator
    m, tools = ftools
    agent = AgentCoordinator()
    agent.function_tools = list(tools.values())
    agent.document_tools = []
    names = [n for n, _, _ in agent._tool_catalog()]
    agent.llm = ScriptedLLM([f"[{names.index('database_query_tool')}]"])
    m.llm = ScriptedLLM(["SELECT shares, purchase_price FROM portfolio_holdings WHERE symbol = 'TSLA' LIMIT 1"])
    import requests

    def offline(*a, **k):
        raise requests.ConnectionError("offline")
    import pytest as _pt
    mp = _pt.MonkeyPatch()
    mp.setattr(requests, "get", offline)
    mp.setattr("time.sleep", lambda s: None)
    import yfinance
    mp.setattr(yfinance, "Ticker", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    try:
        results = agent._route_query("Compare the current Tesla stock price with what our customers paid")
    finally:
        mp.undo()
    assert [r[0] for r in results] == ["database_query_tool", "finance_market_search_tool"]
    assert agent._required_tools("What are Tesla's main risks?") == []


def test_filing_check_keeps_or_drops_10k_tools(ftools):
    """A 10-K tool picked with other tools is kept on YES (e.g. buybacks) and dropped only on a clear NO."""
    from helper_modules.agent_coordinator import AgentCoordinator

    class FakeDocTool:
        class metadata:
            name = "AAPL_10k_filing_tool"
            description = "Apple 10-K"

        class query_engine:
            @staticmethod
            def query(q):
                return "Apple repurchased shares in fiscal 2024 (from the 10-K)."

    m, tools = ftools
    agent = AgentCoordinator()
    agent.function_tools = list(tools.values())
    agent.document_tools = [FakeDocTool()]
    names = [n for n, _, _ in agent._tool_catalog()]
    pick = f"[{names.index('AAPL_10k_filing_tool')}, {names.index('database_query_tool')}]"
    m.llm = ScriptedLLM(["SELECT COUNT(*) AS n FROM customers"] * 2)
    agent.llm = ScriptedLLM([pick, "YES"])
    kept = [r[0] for r in agent._route_query("How much did Apple spend on buybacks in 2024, and how many customers hold it?")]
    assert "AAPL_10k_filing_tool" in kept
    agent.llm = ScriptedLLM([pick, "NO"])
    dropped = [r[0] for r in agent._route_query("How many customers hold Apple?")]
    assert dropped == ["database_query_tool"]

