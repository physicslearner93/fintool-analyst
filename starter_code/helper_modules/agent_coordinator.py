"""
Agent Coordinator Module - Complete Financial Agent with Modular Architecture

This module provides the complete financial agent functionality with intelligent routing,
tool coordination, and backward compatibility. It replaces both modern_financial_agent.py
and financial_agent.py by providing all functionality in a single coordinated system.

Query flow (AgentCoordinator.query):
1. _route_query asks the LLM which of the available tools are needed (it may pick several),
   validates the answer, and falls back to keyword routing if the LLM reply cannot be parsed.
2. The selected tools run in parallel (they are independent: documents, SQL, market API).
3. Database results are checked for PII columns and masked automatically by pii_protection_tool.
4. One result is returned as-is; several results are synthesised by the LLM into one answer.

Key Features:
- Multi-tool coordination with intelligent routing
- Document analysis (10-K filings) for Apple, Google, Tesla
- Database queries with SQL auto-generation and PII protection
- Real-time market data from Yahoo Finance
- Complete backward compatibility for existing notebooks
- Modular architecture using helper modules
"""

import ast
import json
import os
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path

# LlamaIndex imports
from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Environment setup
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.WARNING, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Tools the router may not pick directly (applied automatically instead)
AUTO_ONLY_TOOLS = {"pii_protection_tool"}


class AgentCoordinator:
    """
    Complete Financial Agent with Dynamic Multi-Tool Coordination

    This class combines the functionality of the original modern_financial_agent.py
    and financial_agent.py into a single coordinated system using modular architecture.

    Architecture:
    - Document Tools (3): Individual SEC 10-K filing analysis for Apple, Google, Tesla
    - Function Tools (3): Database SQL queries, real-time market data, PII protection
    - Intelligent Routing: LLM-based tool selection and result synthesis
    - Backward Compatibility: Works with existing notebooks and code
    """

    def __init__(self, companies: List[str] = None, verbose: bool = False):
        """
        Initialize the complete financial agent with modular architecture.

        Args:
            companies: List of company symbols (default: ["AAPL", "GOOGL", "TSLA"])
            verbose: Whether to show detailed operation information
        """
        self.companies = companies if companies is not None else ["AAPL", "GOOGL", "TSLA"]
        self.verbose = verbose
        self.project_root = Path.cwd()  # Use current working directory

        # Company metadata
        self.company_info = {
            "AAPL": {"name": "Apple Inc.", "sector": "Technology"},
            "GOOGL": {"name": "Alphabet Inc.", "sector": "Technology"},
            "TSLA": {"name": "Tesla Inc.", "sector": "Automotive"}
        }

        # Storage for tools and engines
        self.document_tools = []
        self.function_tools = []
        self.llm = None
        self.last_trace: Dict[str, Any] = {}   # routing/timing details of the most recent query

        self._configure_settings()

        # Don't auto-initialize tools - create them lazily when first needed
        self._tools_initialized = False

        if self.verbose:
            print("✅ Financial Agent Coordinator Initialized")
            print(f"   Companies: {self.companies}")
            print(f"   Tools will be created automatically when first query is made")

    def _configure_settings(self):
        """Configure LlamaIndex settings with Vocareum API compatibility

        Creates the gpt-3.5-turbo LLM (temperature 0 for consistent routing) and the
        text-embedding-ada-002 embedding model, both with api_base so a Vocareum key works,
        sets them on Settings, and keeps the LLM in self.llm for routing and synthesis.
        """
        api_base = os.getenv("OPENAI_API_BASE", "https://openai.vocareum.com/v1")
        # Default is gpt-3.5-turbo (project requirement). Vocareum has since disabled gpt-3.5-turbo for some
        # course keys ("Model 'gpt-3.5-turbo' is not available for your organization"); set OPENAI_LLM_MODEL
        # (e.g. gpt-4o-mini) in .env to run with an enabled model without changing code.
        self.llm = OpenAI(model=os.getenv("OPENAI_LLM_MODEL", "gpt-3.5-turbo"), temperature=0, api_base=api_base)
        Settings.llm = self.llm
        Settings.embed_model = OpenAIEmbedding(model="text-embedding-ada-002", api_base=api_base)

    def setup(self, document_tools: List = None, function_tools: List = None):
        """
        Setup all components using the modular architecture.

        Args:
            document_tools: Optional pre-created document tools
            function_tools: Optional pre-created function tools

        This method initializes all tools and sets up the routing system.
        If tools are not provided, they will be created automatically.
        """
        if self.verbose:
            print("🔧 Setting up Advanced Financial Agent (Modular Architecture)...")

        try:
            if document_tools is not None and function_tools is not None:
                # Use provided tools
                self.document_tools = document_tools
                self.function_tools = function_tools
            else:
                # Create tools automatically
                self._create_tools()
            self._tools_initialized = True

            if self.verbose:
                status = self.get_status()
                print(f"✅ Setup complete: {status['document_tools']} document tools, {status['function_tools']} function tools")
                print(f"🎯 System ready: {'✅' if status['ready'] else '❌'}")

        except Exception as e:
            logger.error(f"Setup failed: {e}")
            if self.verbose:
                print(f"❌ Setup failed: {e}")

    def _create_tools(self):
        """Create all tools automatically using helper modules

        Builds the three 10-K document tools (DocumentToolsManager) and the three
        function tools (FunctionToolsManager) and stores them on the coordinator.
        Works both as part of the helper_modules package and as standalone modules.
        """
        try:
            from .document_tools import DocumentToolsManager
            from .function_tools import FunctionToolsManager
        except ImportError:  # module imported directly, not as a package
            from document_tools import DocumentToolsManager
            from function_tools import FunctionToolsManager

        doc_manager = DocumentToolsManager(companies=self.companies, verbose=self.verbose)
        self.document_tools = doc_manager.build_document_tools()

        func_manager = FunctionToolsManager(verbose=self.verbose)
        self.function_tools = func_manager.create_function_tools()

        # The managers set Settings too; restore the coordinator's LLM as the global default
        self._configure_settings()

    def _check_and_apply_pii_protection(self, tool_name: str, result: str) -> str:
        """Check if database results need PII protection and apply it automatically

        This method automatically detects when database queries return sensitive information
        and applies appropriate PII protection using the PII protection tool from function_tools.

        Args:
            tool_name: Name of the tool that generated the result
            result: Raw result string from the tool

        Returns:
            Protected result string with PII masked if necessary
        """

        # Only apply to database query results
        if "database_query_tool" not in tool_name:
            return result

        # Column names come from the last "COLUMNS: [...]" line; error results have none, but they are
        # still scanned below because SQL text or error messages can contain personal values
        columns: List[str] = []
        match = re.search(r"COLUMNS:\s*(\[.*?\])\s*$", result, flags=re.MULTILINE)
        if match:
            try:
                columns = [str(c) for c in ast.literal_eval(match.group(1))]
            except (ValueError, SyntaxError):
                columns = [c.strip().strip("'\"") for c in match.group(1).strip("[]").split(",")]

        pii_fields = self._detect_pii_fields(columns)
        try:
            from .function_tools import contains_personal_data
        except ImportError:
            from function_tools import contains_personal_data
        db_path = self.project_root / "data" / "financial.db"
        if not pii_fields and not contains_personal_data(result, db_path):
            return result  # no sensitive columns or values: pass through unchanged

        pii_tool = next((t for t in self.function_tools if t.metadata.name == "pii_protection_tool"), None)
        if pii_tool is None:
            # Fail closed: never return unmasked PII if the protection tool is missing
            logger.error("PII fields detected but pii_protection_tool is not available")
            return "PII protection unavailable: result withheld because it contains " + ", ".join(sorted(pii_fields))

        if self.verbose:
            print(f"   🔒 PII detected ({sorted(pii_fields) or 'customer values in text'}); applying pii_protection_tool")
        output = pii_tool.call(database_results=result, column_names=str(columns))
        return str(getattr(output, "content", output))

    def _detect_pii_fields(self, field_names: list) -> set:
        """Detect which fields contain PII based on field names

        This method identifies potentially sensitive database fields that need protection.

        Args:
            field_names: List of database column names

        Returns:
            Set of field names that contain PII
        """
        try:
            from .function_tools import classify_pii_field
        except ImportError:
            from function_tools import classify_pii_field
        return {f for f in field_names if classify_pii_field(f)}

    def _tool_catalog(self) -> List[Tuple[str, str, Any]]:
        """All tools the router may choose from, as (name, description, tool)."""
        tools = list(self.document_tools) + [t for t in self.function_tools
                                             if t.metadata.name not in AUTO_ONLY_TOOLS]
        return [(t.metadata.name, t.metadata.description, t) for t in tools]

    def _simple_routing(self, query: str) -> List[Tuple[str, str, Any]]:
        """Keyword-based routing (fallback when the LLM reply cannot be parsed).

        Args:
            query: User's natural language query

        Returns:
            List of selected (tool_name, tool_description, tool) entries
        """
        catalog = self._tool_catalog()
        return [catalog[i] for i in self._keyword_route(query, catalog)]

    def _keyword_route(self, query: str, catalog) -> List[int]:
        """Indices of the tools whose keywords appear in the query."""
        q = query.lower()
        picks = []
        for i, (name, _, _) in enumerate(catalog):
            if name.endswith("_10k_filing_tool"):
                sym = name.split("_")[0]
                aliases = {"AAPL": ["apple", "aapl"], "GOOGL": ["google", "alphabet", "googl"],
                           "TSLA": ["tesla", "tsla"]}.get(sym, [sym.lower()])
                if any(a in q for a in aliases) and any(w in q for w in
                                                        ["risk", "10-k", "revenue", "business", "segment",
                                                         "supply", "competition", "strategy", "filing"]):
                    picks.append(i)
            elif name == "database_query_tool" and any(w in q for w in
                                                         ["customer", "client", "portfolio", "holding", "own",
                                                          "shares", "invest"]):
                picks.append(i)
            elif name == "finance_market_search_tool" and any(w in q for w in
                                                                ["price", "trading", "stock today", "current",
                                                                 "volume", "market"]):
                picks.append(i)
        return picks

    def _intelligent_routing(self, query: str) -> List[Tuple[str, str, Any]]:
        """Ask the LLM which tools are needed for the query (it may select several).

        Args:
            query: User's natural language query

        Returns:
            List of selected (tool_name, tool_description, tool) entries; empty if the
            LLM call fails or its reply cannot be parsed (the caller then uses _simple_routing)
        """
        catalog = self._tool_catalog()
        if not catalog:
            return []
        tool_list = "\n".join(f"{i}. {name}: {desc}" for i, (name, desc, _) in enumerate(catalog))
        prompt = f"""You route financial questions to data tools. Choose EVERY tool needed to fully answer the question.

TOOLS:
{tool_list}

ROUTING GUIDELINES:
- Customers, clients, portfolios, holdings, who owns a stock, share counts, account balances,
  investment profiles or risk tolerance -> database_query_tool
- Current / today's stock price, price change, trading volume -> finance_market_search_tool
- Company business, products, segments, revenue, risks, supply chain, competition, strategy or anything
  "according to the 10-K" -> that company's own *_10k_filing_tool (AAPL = Apple, GOOGL = Google/Alphabet,
  TSLA = Tesla). Pick one filing tool per company the question mentions.
- Questions that combine these (e.g. "customers who own Tesla and the current TSLA price") need ALL the
  matching tools.
- Do not pick tools the question does not need. A question only about the current price, price change or
  volume needs finance_market_search_tool alone. What customers own or paid is in database_query_tool; the
  10-K does not contain customer data. Example: "compare a company's current price with what our customers
  paid" -> database_query_tool + finance_market_search_tool, no 10-K tool. Add a 10-K tool only when the question
  asks for information reported in the filing (risks, segments, revenue, buybacks, dividends, capex, etc.).

QUESTION: {query}

Reply with only a JSON array of tool numbers, for example [0, 3]."""

        try:
            reply = str(self.llm.complete(prompt)).strip()
            match = re.search(r"\[[\d,\s]*\]", reply)
            if match:
                picks = [i for i in json.loads(match.group(0)) if isinstance(i, int) and 0 <= i < len(catalog)]
            else:  # tolerate replies such as "Tools: 0 and 3"
                picks = [int(n) for n in re.findall(r"\b\d+\b", reply) if int(n) < len(catalog)]
        except Exception as e:
            logger.warning(f"LLM routing failed ({e}); using keyword routing")
            picks = []
        return [catalog[i] for i in dict.fromkeys(picks)]

    PRICE_INTENT = re.compile(r"\b(current|today'?s?|latest|live|real[- ]time)\b[^.?]*\bprice|\bstock price|"
                              r"\bshare price|\btrading volume|\bprice (today|now)\b", re.IGNORECASE)
    CUSTOMER_INTENT = re.compile(r"\b(customers?|clients?|portfolios?|holdings?|holders?|shareholders? in our|"
                                 r"our investors?)\b", re.IGNORECASE)

    def _required_tools(self, query: str) -> List[str]:
        """Tools a question explicitly requires (used only to ADD tools the LLM missed, never to remove any).

        Example: "compare the current Tesla price with what customers paid" must use the live market tool;
        without it, a stored database price could be mistaken for the current price.
        """
        needed = []
        if self.PRICE_INTENT.search(query):
            needed.append("finance_market_search_tool")
        if self.CUSTOMER_INTENT.search(query):
            needed.append("database_query_tool")
        return needed

    def _needs_filing(self, query: str) -> bool:
        """Ask the LLM whether the question needs information reported in a company's 10-K filing.

        Returns True on any doubt or failure, so a filing tool is only dropped on a clear "NO".
        """
        prompt = ("A question may have several parts. Look at EACH part separately.\n"
                  "Answer YES if ANY part asks about something a company reports in its annual 10-K filing: business "
                  "description, products, segments, risks or risk factors, revenue, income, other financial "
                  "statement figures, share buybacks, dividends, capital spending, strategy, competition, supply "
                  "chain.\n"
                  "Answer NO only if EVERY part is about our own customers/holdings/portfolios or about a current "
                  "stock price, price change, purchase price or trading volume.\n"
                  f"Question: {query}\nReply with exactly YES or NO.")
        try:
            return not str(self.llm.complete(prompt)).strip().upper().startswith("NO")
        except Exception:
            return True

    def _execute_tool(self, name: str, tool: Any, query: str) -> str:
        """Run one tool on the user's query (document tools via their query engine, function tools via call)."""
        try:
            if hasattr(tool, "query_engine"):          # QueryEngineTool (10-K documents)
                return str(tool.query_engine.query(query))
            output = tool.call(query=query)          # FunctionTool
            return str(getattr(output, "content", output))
        except Exception as e:
            logger.error(f"Tool {name} failed: {e}")
            return f"Tool {name} failed: {e}"

    def _route_query(self, query: str) -> List[Tuple[str, str, Any]]:
        """Use LLM to intelligently route query to appropriate tools

        This method analyzes the user's query and determines which tools are needed
        to provide a complete answer, then executes those tools and returns results.

        Args:
            query: User's natural language query

        Returns:
            List of tuples: (tool_name, tool_description, result)
        """
        catalog = self._tool_catalog()
        if not catalog:
            return []

        selected_entries = self._intelligent_routing(query)
        route_source = "llm"
        if not selected_entries:
            selected_entries = self._simple_routing(query)
            route_source = "keyword fallback"
        names = [e[0] for e in catalog]
        selected = list(dict.fromkeys(names.index(e[0]) for e in selected_entries))
        # Second opinion on 10-K tools picked ALONGSIDE other tools: a focused yes/no LLM check decides whether
        # the question really needs filing content (keyword lists proved too brittle, e.g. "buybacks")
        doc_idx = [i for i in selected if names[i].endswith("_10k_filing_tool")]
        if doc_idx and len(doc_idx) < len(selected) and not self._needs_filing(query):
            selected = [i for i in selected if i not in doc_idx]
            if self.verbose:
                print("   ✂️  10-K tool(s) dropped: the question does not ask for filing content")

        # Safety net: add (never remove) a tool the question explicitly needs but the LLM left out
        for needed in self._required_tools(query):
            if needed in names and names.index(needed) not in selected:
                selected.append(names.index(needed))
                if self.verbose:
                    print(f"   ➕ Added {needed}: the question explicitly asks for that data")

        if self.verbose:
            print(f"   🧭 Routing ({route_source}): {[catalog[i][0] for i in selected] or 'no tools'}")

        # Run the selected tools in parallel; they are independent data sources
        def run(i):
            name, desc, tool = catalog[i]
            start = time.time()
            result = self._execute_tool(name, tool, query)
            result = self._check_and_apply_pii_protection(name, result)
            return name, desc, result, round(time.time() - start, 2)

        with ThreadPoolExecutor(max_workers=max(1, len(selected))) as pool:
            outputs = list(pool.map(run, selected))

        self.last_trace = {"query": query, "route_source": route_source,
                           "tools": [{"tool": n, "seconds": s} for n, _, _, s in outputs]}
        return [(name, desc, result) for name, desc, result, _ in outputs]

    def query(self, question: str, verbose: bool = None) -> str:
        """Process query with dynamic tool routing and result synthesis

        This is the main entry point for the financial agent. It handles:
        1. Tool routing and selection using LLM
        2. Multi-tool execution
        3. Result synthesis for comprehensive answers
        4. Automatic PII protection

        Args:
            question: User's financial question
            verbose: Whether to show detailed processing info

        Returns:
            Comprehensive answer synthesized from relevant tools
        """

        # Use instance verbose if parameter not provided
        if verbose is None:
            verbose = self.verbose

        # Ensure tools are initialized
        if not self._tools_initialized:
            self.setup()
            self._tools_initialized = True

        if verbose:
            print(f"🎯 Query: {question}")

        try:
            previous_verbose, self.verbose = self.verbose, verbose
            try:
                results = self._route_query(question)
            finally:
                self.verbose = previous_verbose

            if verbose:
                print(f"   🛠️ Tools used: {[name for name, _, _ in results] or 'none'}")

            if not results:
                return ("I could not match this question to any available data source. I can answer questions about "
                        "the 2024 10-K filings of Apple, Google and Tesla, the customer portfolio database, and "
                        "current AAPL/GOOGL/TSLA stock prices.")

            # Single tool: return its result directly (no synthesis cost)
            if len(results) == 1:
                return results[0][2]

            # Multiple tools: synthesise one coherent answer
            if verbose:
                print(f"   🧩 Synthesising {len(results)} tool results")
            return self._synthesize_results(question, results)

        except Exception as e:
            logger.error(f"Query failed: {e}")
            return f"Sorry, the query could not be completed: {e}"

    def _synthesize_results(self, question: str, results: List[Any]) -> str:
        """Combine several tool results into one answer with the LLM.

        Args:
            question: The user's question
            results: (tool_name, description, result) tuples or dicts with 'tool' and 'result' keys

        Returns:
            One integrated answer that cites which source each key fact came from
        """
        items = []
        for r in results:
            if isinstance(r, dict):
                items.append((r.get("tool", "tool"), str(r.get("result", ""))))
            else:
                items.append((r[0], str(r[-1])))
        sources = "\n\n".join(f"=== SOURCE {i + 1}: {name} ===\n{result}" for i, (name, result) in enumerate(items))
        computed = self._compute_position_figures(items)
        if computed:
            sources += ("\n\n=== COMPUTED FIGURES (exact, calculated in Python from the sources above; copy these "
                        "numbers, do not recalculate) ===\n" + computed)
        prompt = f"""You are a financial analyst. Answer the user's question by combining the sources below.

QUESTION: {question}

{sources}

INSTRUCTIONS:
- Use only facts stated in the sources; if a source reports an error or missing data, say so.
- Connect the sources (e.g. relate customer holdings to the current price, or the price move to risks in the 10-K).
- Keep three prices distinct: the LIVE market price (market data source), stored database prices or valuations
  (customer database), and the PURCHASE price customers paid per share. Never present a stored database price
  as the current price.
- The date of the live price is the timestamp shown in the market data source; never attach a date taken from
  a 10-K filing (e.g. a share-count or filing date) to a market price.
- Only discuss gains or losses when the question asks about them, what customers paid, or performance.
- Use the COMPUTED FIGURES section for every per-holding value, gain or loss; never do this arithmetic yourself.
- Gains or losses: only from (live price - purchase price) x shares, as given in COMPUTED FIGURES.
  If the question asks about gains, losses or what customers paid and no source contains purchase_price, say the
  purchase price was not retrieved instead of computing anything.
  Do not infer gains or losses from any other comparison, and never invent or assume a purchase price.
- Do not say which price a stored database value (such as current_value) was calculated from unless a source
  states it; report it as "stored value in the customer database".
- 10-K figures describe fiscal year 2024; label them as such and do not present them as current or recent figures.
  When quoting a multi-year figure, state the exact period and any assumption the source gives (e.g. dividends
  reinvested), never "the past N years".
- Label database current_value as "stored value", never as "current value". Database prices (close_price,
  stored_close_price) are stored historical values; only the market data source gives the current price. If no
  market data source is present, say the live price was not retrieved.
- Keep any masked values (***) masked; never reconstruct personal data.
- Cite which source each key fact comes from (10-K filing, customer database, or market data).
- Be concise and structured: short paragraphs or bullet points.

ANSWER:"""
        try:
            return str(self.llm.complete(prompt)).strip()
        except Exception as e:  # LLM failure: still return the raw facts rather than nothing
            logger.error(f"Synthesis failed: {e}")
            return "Synthesis unavailable; individual results:\n\n" + sources

    def _compute_position_figures(self, items: List[Tuple[str, str]]) -> str:
        """Exact per-holding figures from database rows and live prices (so the LLM never does arithmetic).

        For each database row with shares (and a symbol, or a single priced symbol in the market data):
        value at the live price = shares x price; if purchase_price is present,
        gain/loss = (price - purchase_price) x shares.
        """
        prices = {}
        for name, text in items:
            if name == "finance_market_search_tool":
                for sym, price in re.findall(r"^([A-Z]{2,5}): \$([\d,]+\.\d+)", text, flags=re.MULTILINE):
                    if "Last stored close" not in text.split(sym + ":", 1)[1].split("\n", 1)[0]:
                        prices[sym] = float(price.replace(",", ""))
        rows = []
        for name, text in items:
            if name == "database_query_tool":
                for line in text.splitlines():
                    line = line.strip()
                    if line.startswith("{") and line.endswith("}"):
                        try:
                            row = ast.literal_eval(line)
                        except (ValueError, SyntaxError):
                            continue
                        if isinstance(row, dict) and "shares" in row:
                            rows.append(row)
        if not prices or not rows:
            return ""
        out = []
        for n, row in enumerate(rows, 1):
            sym = row.get("symbol") or (next(iter(prices)) if len(prices) == 1 else None)
            if sym not in prices:
                continue
            price, shares = prices[sym], float(row["shares"])
            parts = [f"Row {n} ({sym}): {shares:g} shares x live ${price:,.2f} = ${shares * price:,.2f} at the live price"]
            if row.get("current_value") is not None:
                parts.append(f"stored value in database ${float(row['current_value']):,.2f}")
            if row.get("purchase_price") is not None:
                cost = float(row["purchase_price"])
                gain = (price - cost) * shares
                parts.append(f"cost ${cost:,.2f}/share; gain/loss = ({price:,.2f} - {cost:,.2f}) x {shares:g} = "
                             f"{'+' if gain >= 0 else '-'}${abs(gain):,.2f} ({'gain' if gain >= 0 else 'loss'})")
            out.append("; ".join(parts))
        return "\n".join(out)

    def list_available_tools(self) -> List[str]:
        """Names of all created tools (document tools first, then function tools)."""
        return [t.metadata.name for t in list(self.document_tools) + list(self.function_tools)]

    def get_available_tools(self) -> Dict[str, Any]:
        """
        Get information about available tools with full compatibility.

        Returns:
            Dictionary with comprehensive tool information
        """
        return {
            "document_tools": ["apple", "google", "tesla"] if len(self.document_tools) >= 3 else [],
            "function_tools": ["sql", "market", "pii"] if len(self.function_tools) >= 3 else [],
            "total_tools": len(self.document_tools) + len(self.function_tools),
            "document_tool_count": len(self.document_tools),
            "function_tool_count": len(self.function_tools)
        }

    def get_status(self) -> Dict[str, Any]:
        """
        Get comprehensive agent status with full compatibility.

        Returns:
            Dictionary with detailed status information
        """
        tool_count = len(self.document_tools) + len(self.function_tools)
        system_ready = len(self.document_tools) >= 3 and len(self.function_tools) >= 3

        return {
            "companies": self.companies,
            "document_tools": len(self.document_tools),
            "function_tools": len(self.function_tools),
            "total_tools": tool_count,
            "ready": system_ready,
            "architecture": "modular",
            "coordinator_ready": system_ready,
            "available_companies": ['AAPL', 'GOOGL', 'TSLA'],
            "capabilities": [
                "Document analysis (10-K filings)",
                "Database queries (customer portfolios)",
                "Real-time market data",
                "PII protection",
                "Multi-tool coordination",
                "Intelligent routing"
            ],
            "system_ready": system_ready
        }
