"""
Function Tools Module - Database queries, market data, and PII protection

This module provides function-based tools for SQL generation, market data retrieval,
and PII protection. These are the core business logic tools that enable the agent
to access database information and current market data.

Tools created by FunctionToolsManager.create_function_tools():
1. database_query_tool        natural language -> SQL (LLM) -> SQLite -> formatted rows + COLUMNS line
2. finance_market_search_tool natural language -> tickers -> Yahoo Finance quote (with retries/fallbacks)
3. pii_protection_tool        database result text + column names -> same text with PII fields masked

Design decisions:
- The SQL schema given to the LLM is read from the live database (PRAGMA table_info), so the
  prompt can never describe a table or column that does not exist.
- Generated SQL is restricted to a single read-only SELECT/WITH statement and executed on a
  read-only connection, so a bad generation cannot modify data.
- Failed SQL is retried with the database error message added to the prompt (up to 2 retries).
- Database output always ends with a "COLUMNS: [...]" line; the coordinator uses it to decide
  whether PII protection must run.
"""

import ast
import json
import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import List, Tuple

import requests

# LlamaIndex imports
from llama_index.core import Settings
from llama_index.core.tools import FunctionTool
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Environment setup
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

MAX_SQL_RETRIES = 2
MAX_ROWS = 50
SYMBOL_ALIASES = {
    "AAPL": ["aapl", "apple"],
    "TSLA": ["tsla", "tesla"],
    "GOOGL": ["googl", "goog", "google", "alphabet"],
}

# PII column-name patterns shared with the coordinator's detection
# Patterns are matched against "_"-separated tokens of the column name (b = token boundary), so
# 'capacity' is not mistaken for 'city' and 'company_name' is not a personal name.
_B = r"(?:^|_)"
_E = r"(?:_|$)"
PII_PATTERNS = {
    "email": re.compile(rf"{_B}e_?mail(_?address)?{_E}|email"),
    "phone": re.compile(rf"{_B}(phone|mobile|cell|telephone|tel|fax)(_?(number|no))?{_E}|phone"),
    "first_name": re.compile(rf"{_B}(first|given|f)_?name{_E}"),
    "last_name": re.compile(rf"{_B}(last|family|sur|l)_?name{_E}|{_B}surname{_E}"),
    "full_name": re.compile(rf"^(full_?)?name$|{_B}(customer|client|person|holder|owner|account_holder|investor)_?(full_?)?name{_E}"),
    "address": re.compile(rf"{_B}(address|addr|street|city|zip|zipcode|postal|postcode)(_?code)?{_E}"),
    "ssn": re.compile(rf"{_B}(ssn|social_security(_number)?|tax_id|tin){_E}"),
    "dob": re.compile(rf"{_B}(dob|date_of_birth|birth_?date){_E}"),
    "account_number": re.compile(rf"{_B}(account_(number|no)|iban|routing(_number)?|card_?number){_E}"),
}


def classify_pii_field(field_name: str):
    """Return the PII category for a column name (email, phone, ...) or None if it is not PII.

    A bare 'name' column counts as a personal name (it may be an alias such as
    first_name || ' ' || last_name AS name); values that are company names are left
    unmasked later by the PII tool.
    """
    name = re.sub(r"[^a-z0-9]+", "_", str(field_name).strip().lower()).strip("_")
    for category, pattern in PII_PATTERNS.items():
        if pattern.search(name):
            return category
    return None


EMAIL_RE = re.compile(r"[\w.+-]+@([\w-]+\.[\w.]+)")
PHONE_RE = re.compile(r"(?<![\d$.,])(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]\d{4}(?![\d.,])")
_PII_CACHE = {}


def known_personal_values(db_path) -> dict:
    """Customer names, emails and phones stored in the database, mapped to their PII type.

    Used to catch personal data that appears under any column alias or inside SQL text.
    Cached per database file (keyed by path and modification time).
    """
    from pathlib import Path as _P
    p = _P(db_path)
    if not p.exists():
        return {}
    key = (str(p), p.stat().st_mtime)
    if key not in _PII_CACHE:
        values = {}
        try:
            conn = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True)
            for first, last, email, phone in conn.execute("SELECT first_name, last_name, email, phone FROM customers"):
                for v, kind in ((first, "first_name"), (last, "last_name"), (email, "email"), (phone, "phone")):
                    if v and len(str(v)) >= 2:
                        values[str(v)] = kind
            companies = {r[0] for r in conn.execute("SELECT name FROM companies")}
            conn.close()
        except sqlite3.Error:
            companies = set()
        _PII_CACHE.clear()
        _PII_CACHE[key] = (values, companies)
    return _PII_CACHE[key][0]


def known_company_names(db_path) -> set:
    """Company names stored in the database (a 'name' column holding these is not personal data)."""
    known_personal_values(db_path)
    return next(iter(_PII_CACHE.values()))[1] if _PII_CACHE else set()


PERSONAL_LITERAL_RE = re.compile(
    r"((?<![\w.])(?:\w+\.)?(?:first_name|last_name|email|phone)\s*(?:=|LIKE|<>|!=)\s*)'([^']*)'",
    flags=re.IGNORECASE)


def contains_personal_data(text: str, db_path) -> bool:
    """True if the text contains a stored customer name/email/phone, any email or phone pattern,
    or a SQL literal compared with a personal column (e.g. first_name = 'Zelda', even if not stored)."""
    if EMAIL_RE.search(text) or PHONE_RE.search(text) or PERSONAL_LITERAL_RE.search(text):
        return True
    for value in known_personal_values(db_path):
        if re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, flags=re.IGNORECASE):
            return True
    return False


def _mask_value_by_kind(kind: str, text: str) -> str:
    if kind == "email" and "@" in text:
        return "***@" + text.split("@", 1)[1]
    if kind == "phone":
        digits = re.sub(r"\D", "", text)
        return f"***-***-{digits[-4:]}" if len(digits) >= 4 else "***"
    return "****"


def redact_known_values(text: str, db_path) -> str:
    """Mask stored customer values, emails, phones and PII literals in SQL predicates wherever they appear."""
    # literals compared with personal columns in SQL: first_name = 'Alice', email LIKE '%a@b.com%'
    # (only customer columns: a company filter such as co.name LIKE '%Tesla%' stays readable)
    text = PERSONAL_LITERAL_RE.sub(lambda m: m.group(1) + "'****'", text)
    for value, kind in sorted(known_personal_values(db_path).items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"(?<!\w){re.escape(value)}(?!\w)", _mask_value_by_kind(kind, value), text,
                      flags=re.IGNORECASE)
    text = EMAIL_RE.sub(r"***@\1", text)
    text = PHONE_RE.sub(lambda m: "***-***-" + re.sub(r"\D", "", m.group(0))[-4:], text)
    return text


class FunctionToolsManager:
    """Manager for all function tools - Database, market data, and PII protection"""

    def __init__(self, verbose: bool = False):
        """Initialize function tools manager

        Args:
            verbose: Whether to print detailed progress information
        """
        self.verbose = verbose
        self.project_root = Path.cwd()
        self.db_path = self.project_root / "data" / "financial.db"
        self.llm = None

        # Database schema for SQL generation
        self.db_schema = self._get_database_schema()

        # Storage for tools
        self.function_tools = []

        self._configure_settings()

        if self.verbose:
            print("✅ Function Tools Manager Initialized")

    def _configure_settings(self):
        """Configure LlamaIndex settings (Vocareum compatible).

        Creates the gpt-3.5-turbo LLM (temperature 0, so the same question yields the same SQL),
        sets Settings.llm and Settings.embed_model, and keeps the LLM in self.llm for the tools.
        Both models receive api_base so a Vocareum key is routed to Vocareum's endpoint.
        """
        api_base = os.getenv("OPENAI_API_BASE", "https://openai.vocareum.com/v1")
        # Default is gpt-3.5-turbo (project requirement). Vocareum has since disabled gpt-3.5-turbo for some
        # course keys ("Model 'gpt-3.5-turbo' is not available for your organization"); set OPENAI_LLM_MODEL
        # (e.g. gpt-4o-mini) in .env to run with an enabled model without changing code.
        self.llm = OpenAI(model=os.getenv("OPENAI_LLM_MODEL", "gpt-3.5-turbo"), temperature=0, api_base=api_base)
        Settings.llm = self.llm
        Settings.embed_model = OpenAIEmbedding(model="text-embedding-ada-002", api_base=api_base)

    def _get_database_schema(self) -> str:
        """Get the database schema with relationships for SQL generation

        The column list is read from the live database so the LLM never sees a table or
        column that does not exist; relationships and query tips are added as guidance.

        Returns:
            String containing the database schema with table relationships
        """
        try:
            if not self.db_path.exists():
                return f"Schema error: database not found at {self.db_path}. Run: python data/build_database.py"
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
            tables = [t[0] for t in cursor.fetchall()]
            lines = ["Database Schema (SQLite), read from the live database:", ""]
            for table in tables:
                cols = cursor.execute(f"PRAGMA table_info({table})").fetchall()
                col_text = ", ".join(f"{c[1]} {c[2]}{' PRIMARY KEY' if c[5] else ''}" for c in cols)
                lines.append(f"TABLE {table}({col_text})")
            dates = cursor.execute("SELECT MIN(date), MAX(date) FROM market_data").fetchone() \
                if "market_data" in tables else (None, None)
            conn.close()

            lines += ["", """RELATIONSHIPS:
- portfolio_holdings.customer_id -> customers.id
- portfolio_holdings.symbol -> companies.symbol
- market_data.symbol -> companies.symbol

IMPORTANT FACTS:
- customers holds personal data (first_name, last_name, email, phone) plus investment_profile
  (conservative/moderate/aggressive), risk_tolerance (low/medium/high), account_balance, total_portfolio_value.
- portfolio_holdings: shares = share count, purchase_price = price paid PER SHARE, current_value = the holding's
  value as STORED in the database (a stored valuation, not computed from the live market price).
- customers.total_portfolio_value is each customer's whole-portfolio value; use it (one row per customer) for
  questions about customer portfolio values. Use portfolio_holdings only for individual positions.
- market_data has ONE ROW PER SYMBOL PER DAY""" + (f" ({dates[0]} to {dates[1]})" if dates[0] else "") + """.
  For the latest price join on the latest date:
  JOIN market_data md ON md.symbol = ph.symbol AND md.date = (SELECT MAX(date) FROM market_data WHERE symbol = ph.symbol)
  Joining market_data without a date filter repeats every row once per day.
- market_data.close_price is a STORED historical close, not a live price. Alias it as stored_close_price,
  never as current_price; live prices come from a separate market-data tool.
- Symbols are 'AAPL', 'GOOGL', 'TSLA'. Company names: use companies.name LIKE '%Tesla%' etc.

COMMON QUERY PATTERNS:
1. Customer holdings with names:
   SELECT c.first_name, c.last_name, ph.symbol, ph.shares, ph.current_value
   FROM customers c JOIN portfolio_holdings ph ON c.id = ph.customer_id
2. Holdings with company information:
   SELECT ph.symbol, co.name, ph.shares, ph.current_value, co.sector
   FROM portfolio_holdings ph JOIN companies co ON ph.symbol = co.symbol
3. Total value held per stock:
   SELECT ph.symbol, SUM(ph.shares) AS total_shares, SUM(ph.current_value) AS total_value
   FROM portfolio_holdings ph GROUP BY ph.symbol"""]
            return "\n".join(lines)

        except Exception as e:
            return f"Schema error: {e}\n\nFallback basic schema available."

    def create_function_tools(self):
        """Create function tools for database, market data, and PII protection

        This method creates three main function tools:
        1. Database Query Tool - Generates and executes SQL queries
        2. Market Search Tool - Fetches real-time stock data
        3. PII Protection Tool - Masks sensitive information

        Returns:
            List of FunctionTool objects
        """
        if self.verbose:
            print("🛠️ Creating function tools...")

        # Clear existing tools
        self.function_tools = []

        # 1. DATABASE QUERY TOOL
        def database_query_tool(query: str) -> str:
            """Generate and execute SQL queries for customer/portfolio database

            This tool takes a natural language query, converts it to SQL using
            the LLM, executes it against the database, and returns formatted results.

            Args:
                query: Natural language question about the database

            Returns:
                String containing SQL query and formatted results
            """

            def generate_sql(query_text: str, error_context: str = None) -> str:
                """Generate SQL query from natural language using LLM"""
                prompt = f"""You are an expert SQLite analyst. Write ONE SQLite query that answers the question.

{self.db_schema}

RULES:
- Output only the SQL, no explanation and no markdown.
- Read-only: a single SELECT (or WITH ... SELECT) statement.
- Select only the columns needed to answer the question; when the question is about customers,
  include the customer's first_name and last_name.
- Use explicit JOINs with the relationships above. Use ROUND(x, 2) for money values.
- Limit to {MAX_ROWS} rows unless the question asks for an aggregate.

QUESTION: {query_text}
"""
                if error_context:
                    prompt += f"""
YOUR PREVIOUS ATTEMPT FAILED. Fix it.
{error_context}
"""
                prompt += "\nSQL:"
                raw = str(self.llm.complete(prompt)).strip()
                # Clean up: strip markdown fences and any leading "SQL:" label
                raw = re.sub(r"```(?:sql)?", "", raw, flags=re.IGNORECASE).replace("```", "").strip()
                raw = re.sub(r"^\s*sql\s*:\s*", "", raw, flags=re.IGNORECASE)
                # Keep only the first statement
                sql = raw.split(";")[0].strip()
                return sql

            def execute_sql(sql_query: str) -> Tuple[bool, list, list, str]:
                """Execute SQL and return (success, results, column_names, error)"""
                if not re.match(r"^\s*(SELECT|WITH)\b", sql_query, flags=re.IGNORECASE):
                    return False, None, None, "Only read-only SELECT queries are allowed"
                if not self.db_path.exists():
                    return False, None, None, f"Database not found at {self.db_path}"
                conn = None
                try:
                    # read-only connection: generated SQL can never modify data
                    conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
                    cursor = conn.cursor()
                    cursor.execute(sql_query)
                    rows = cursor.fetchmany(MAX_ROWS)
                    columns = [d[0] for d in cursor.description] if cursor.description else []
                    return True, rows, columns, ""
                except sqlite3.Error as e:
                    return False, None, None, f"{type(e).__name__}: {e}"
                finally:
                    if conn is not None:
                        conn.close()

            try:
                sql = generate_sql(query)
                error = ""
                for attempt in range(MAX_SQL_RETRIES + 1):
                    if self.verbose:
                        print(f"   🗄️ SQL (attempt {attempt + 1}): {redact_known_values(sql, self.db_path)}")
                    ok, rows, columns, error = execute_sql(sql)
                    if ok:
                        break
                    logger.warning(f"SQL failed (attempt {attempt + 1}): {redact_known_values(error, self.db_path)}")
                    if attempt < MAX_SQL_RETRIES:
                        sql = generate_sql(query, error_context=f"SQL: {sql}\nERROR: {error}")
                else:
                    return (f"SQL Query: {redact_known_values(sql, self.db_path)}\n\nDatabase error after "
                            f"{MAX_SQL_RETRIES + 1} attempts: {redact_known_values(error, self.db_path)}")

                # Make column keys unique (SELECT c.id, ph.id would otherwise collapse to one 'id')
                used, keys = set(), []
                for col in columns:
                    key, n = col, 1
                    while key in used or (key != col and key in columns):
                        n += 1
                        key = f"{col}_{n}"
                    used.add(key)
                    keys.append(key)
                if not rows:
                    result_lines = ["(no rows matched)"]
                else:
                    result_lines = [str(dict(zip(keys, row))) for row in rows]
                return (f"SQL Query: {sql}\n\nDatabase Results ({len(rows)} rows):\n"
                        + "\n".join(result_lines) + f"\nCOLUMNS: {keys}")

            except Exception as e:
                return f"Database system error: {e}"

        # 2. MARKET DATA TOOL
        def finance_market_search_tool(query: str) -> str:
            """Get real current stock prices and market information

            This tool fetches real-time stock data from Yahoo Finance API
            for Apple (AAPL), Tesla (TSLA), and Google (GOOGL).

            Args:
                query: Natural language query mentioning companies

            Returns:
                String containing current market data
            """

            def get_real_stock_data(symbol: str) -> dict:
                """Fetch real stock data from Yahoo Finance API (chart endpoint, retried with backoff)"""
                url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
                headers = {"User-Agent": "Mozilla/5.0 (financial-agent course project)"}
                last_error = ""
                for attempt in range(3):
                    try:
                        resp = requests.get(url, headers=headers, params={"interval": "1d", "range": "5d"},
                                            timeout=10)
                        if resp.status_code == 429:  # rate limited: back off and retry
                            last_error = "rate limited (HTTP 429)"
                            time.sleep(1.5 * (attempt + 1))
                            continue
                        resp.raise_for_status()
                        result = resp.json()["chart"]["result"][0]
                        meta = result["meta"]
                        price = float(meta["regularMarketPrice"])
                        # Daily change must use the PREVIOUS DAY's close. chartPreviousClose is the close before
                        # the first bar of the requested 5-day range, so it is only a last resort.
                        raw_closes = result.get("indicators", {}).get("quote", [{}])[0].get("close", []) or []
                        stamps = result.get("timestamp", []) or []
                        prev = meta.get("regularMarketPreviousClose") or meta.get("previousClose")
                        if prev is None and raw_closes:
                            # keep bars aligned with their timestamps; take the last close dated BEFORE the
                            # current market session (missing bars are skipped, not shifted)
                            offset = meta.get("gmtoffset", 0) or 0
                            mkt_day = time.gmtime(meta.get("regularMarketTime", time.time()) + offset)[:3]
                            if len(stamps) == len(raw_closes):
                                earlier = [c for t, c in zip(stamps, raw_closes)
                                           if c is not None and time.gmtime(t + offset)[:3] < mkt_day]
                            else:
                                earlier = [c for c in raw_closes[:-1] if c is not None]
                            prev = earlier[-1] if earlier else None
                        # chartPreviousClose is the close before the 5-day window, NOT the prior day: never used
                        prev = float(prev) if prev else None
                        volume = meta.get("regularMarketVolume")
                        if volume is None:
                            vols = [v for v in result.get("indicators", {}).get("quote", [{}])[0].get("volume", []) if v]
                            volume = vols[-1] if vols else None
                        change = (price - prev) if prev else None
                        return {"success": True, "symbol": symbol, "price": price, "previous_close": prev,
                                "change": change, "change_percent": (change / prev * 100) if prev else None,
                                "volume": volume, "currency": meta.get("currency", "USD"),
                                "market_time": time.strftime("%Y-%m-%d %H:%M",
                                                             time.localtime(meta.get("regularMarketTime", time.time()))),
                                "source": "Yahoo Finance"}
                    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as e:
                        last_error = f"{type(e).__name__}: {e}"
                        time.sleep(0.5 * (attempt + 1))
                # Fallback 1: yfinance library (different Yahoo endpoints)
                try:
                    import yfinance as yf
                    hist = yf.Ticker(symbol).history(period="5d")
                    if len(hist) >= 2:
                        price, prev = float(hist["Close"].iloc[-1]), float(hist["Close"].iloc[-2])
                        return {"success": True, "symbol": symbol, "price": price, "previous_close": prev,
                                "change": price - prev, "change_percent": (price - prev) / prev * 100,
                                "volume": int(hist["Volume"].iloc[-1]), "currency": "USD",
                                "market_time": str(hist.index[-1].date()), "source": "Yahoo Finance (yfinance)"}
                except Exception as e:
                    last_error += f"; yfinance: {e}"
                return {"success": False, "symbol": symbol, "error": last_error or "unknown error"}

            def db_snapshot(symbol: str):
                """Fallback 2: latest stored close from the local database, clearly labelled as not live."""
                try:
                    conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
                    row = conn.execute("SELECT close_price, volume, date FROM market_data WHERE symbol=? "
                                       "ORDER BY date DESC LIMIT 1", (symbol,)).fetchone()
                    conn.close()
                    return row
                except Exception:
                    return None

            try:
                text = query.lower()
                symbols = [s for s, aliases in SYMBOL_ALIASES.items()
                           if any(re.search(rf"\b{a}\b", text) for a in aliases)]
                note = ""
                if not symbols:
                    symbols = list(SYMBOL_ALIASES)
                    note = "No specific company recognised in the query; showing all covered stocks (AAPL, GOOGL, TSLA).\n"

                lines = ["📈 MARKET DATA", note.rstrip()] if note else ["📈 MARKET DATA"]
                for symbol in symbols:
                    data = get_real_stock_data(symbol)
                    if data["success"]:
                        vol = f"{int(data['volume']):,}" if data.get("volume") else "n/a"
                        if data["change"] is None:
                            move = "change n/a (previous close unavailable)"
                        else:
                            arrow = "▲" if data["change"] >= 0 else "▼"
                            move = (f"{arrow} {data['change']:+,.2f} ({data['change_percent']:+.2f}%) | "
                                    f"Prev close ${data['previous_close']:,.2f}")
                        lines.append(f"{symbol}: ${data['price']:,.2f} {move} | Volume {vol} | "
                                     f"{data['market_time']} | Source: {data['source']}")
                    else:
                        snap = db_snapshot(symbol)
                        if snap:
                            lines.append(f"{symbol}: live quote unavailable ({data['error']}). Last stored close in "
                                         f"database: ${snap[0]:,.2f} on {snap[2]} (volume {int(snap[1]):,}); "
                                         f"not real-time.")
                        else:
                            lines.append(f"{symbol}: market data unavailable ({data['error']}). Please try again later.")
                return "\n".join(lines)

            except Exception as e:
                return f"Market data error: {e}"

        # 3. PII PROTECTION TOOL
        def pii_protection_tool(database_results: str, column_names: str) -> str:
            """Automatically mask PII fields in database results

            This tool identifies and masks personally identifiable information
            in database query results based on column names and content patterns.

            Args:
                database_results: Raw database results as string
                column_names: List of column names (as string)

            Returns:
                String with PII fields masked for privacy protection
            """

            def detect_pii_fields(field_names: list) -> set:
                """Detect which fields contain PII based on field names"""
                return {f for f in field_names if classify_pii_field(f)}

            def mask_field_value(field_name: str, value: str) -> str:
                """Apply appropriate masking based on field type"""
                if value is None:
                    return value
                text = str(value)
                kind = classify_pii_field(field_name)
                if kind == "email" and "@" in text:
                    return "***@" + text.split("@", 1)[1]                      # abc@gmail.com -> ***@gmail.com
                if kind in ("phone",):
                    digits = re.sub(r"\D", "", text)
                    return f"***-***-{digits[-4:]}" if len(digits) >= 4 else "***"  # 555-123-7890 -> ***-***-7890
                if kind == "ssn":
                    digits = re.sub(r"\D", "", text)
                    return f"***-**-{digits[-4:]}" if len(digits) >= 4 else "***"
                if kind == "account_number":
                    return "****" + text[-4:] if len(text) > 4 else "****"
                if kind == "address":
                    return "[address masked]"
                if kind == "dob":
                    return "****-**-**"
                return "****"   # names: John -> **** (fixed length, so the mask does not reveal name length)

            # Parse column names: accepts "['a', 'b']", '["a","b"]' or "a, b"
            try:
                parsed = ast.literal_eval(column_names) if column_names.strip().startswith("[") else None
            except (ValueError, SyntaxError):
                parsed = None
            fields = [str(c).strip().strip("'\"") for c in (parsed or column_names.strip("[]").split(","))]
            pii_fields = detect_pii_fields([f for f in fields if f])
            has_values = contains_personal_data(database_results, self.db_path)
            if not pii_fields and not has_values:
                return database_results
            companies = known_company_names(self.db_path)
            sql_line = next((l for l in database_results.splitlines() if l.strip().startswith("SQL Query:")), "")
            reads_customers = (not sql_line) or re.search(r"\bcustomers\b", sql_line, flags=re.IGNORECASE)
            if not reads_customers:   # e.g. SELECT UPPER(name) AS name FROM companies: company names, not PII
                pii_fields = {f for f in pii_fields if classify_pii_field(f) != "full_name"}

            out_lines, masked_rows = [], 0
            for line in database_results.splitlines():
                stripped = line.strip()
                if stripped.startswith("SQL Query:"):
                    out_lines.append(redact_known_values(line, self.db_path))
                    continue
                if stripped.startswith("{") and stripped.endswith("}"):
                    try:
                        row = ast.literal_eval(stripped)
                        if isinstance(row, dict):
                            for f in pii_fields:
                                if f in row:
                                    if classify_pii_field(f) == "full_name" and str(row[f]).strip().lower() in \
                                            {c.lower() for c in companies}:
                                        continue          # e.g. companies.name = 'Apple Inc.' is not personal data
                                    row[f] = mask_field_value(f, row[f])
                            for k, v in row.items():  # stored customer values under any other alias
                                if isinstance(v, str) and k not in pii_fields:
                                    row[k] = redact_known_values(v, self.db_path)
                            out_lines.append(line[:len(line) - len(line.lstrip())] + str(row))
                            masked_rows += 1
                            continue
                    except (ValueError, SyntaxError):
                        pass
                # Free-text lines ("Customer: John Doe, Email: a@b.com, Phone: 555-1234"):
                # mask the value after any label that names a PII field, then catch stray emails/phones
                for f in pii_fields:
                    labels = {f, f.replace("_", " ")}
                    if "_" in f:
                        labels.add(f.split("_")[0])          # customer_name -> "customer"
                    for label in sorted(labels, key=len, reverse=True):
                        line = re.sub(rf"(\b{re.escape(label)}\b\s*[:=]\s*)([^,;|\n]+)",
                                      lambda m, f=f: m.group(1) + mask_field_value(f, m.group(2).strip()),
                                      line, flags=re.IGNORECASE)
                out_lines.append(redact_known_values(line, self.db_path))

            scope = f"in {masked_rows} result row(s)" if masked_rows else "in the text"
            what = f"fields {sorted(pii_fields)}" if pii_fields else "no PII-named fields"
            notice = (f"\n🔒 PII PROTECTION APPLIED: masked {what} {scope}, plus any stored customer names, emails "
                      f"or phone numbers found elsewhere (including SQL text). Non-PII fields are unchanged.")
            return "\n".join(out_lines) + notice

        # Wrap each function as a FunctionTool with routing-friendly names and descriptions
        self.function_tools = [
            FunctionTool.from_defaults(
                fn=database_query_tool, name="database_query_tool",
                description=("Query the internal SQLite database of customers and their stock portfolios. Use for "
                             "questions about customers, who owns which stock, share counts, holding values, "
                             "investment profiles, risk tolerance, account balances and stored historical prices. "
                             "Input: the natural language question. Converts it to SQL and returns rows with a "
                             "COLUMNS line.")),
            FunctionTool.from_defaults(
                fn=finance_market_search_tool, name="finance_market_search_tool",
                description=("Get the current/real-time stock price, daily change, change percent and trading volume "
                             "for Apple (AAPL), Tesla (TSLA) and Google/Alphabet (GOOGL) from Yahoo Finance. "
                             "Use for current price, today's movement or trading activity questions.")),
            FunctionTool.from_defaults(
                fn=pii_protection_tool, name="pii_protection_tool",
                description=("Mask personally identifiable information (names, emails, phone numbers, addresses, "
                             "SSNs) in database results. Inputs: database_results text and column_names list. "
                             "Applied automatically by the coordinator to database results.")),
        ]

        if self.verbose:
            print(f"   ✅ Function tools created: {[t.metadata.name for t in self.function_tools]}")

        return self.function_tools

    def get_tools(self):
        """Get all function tools

        Returns:
            List of FunctionTool objects
        """
        return self.function_tools
