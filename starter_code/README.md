# Agentic EDGAR-RAG with Multi-Tool Coordination - Starter Code

## 🎯 Project Overview

In this project, you'll build a sophisticated **6-tool agentic system** that intelligently coordinates between document analysis, database queries, and real-time market data to provide comprehensive financial insights.

## 📊 Grading Rubric

Please review the **[GRADING_RUBRIC.md](GRADING_RUBRIC.md)** file for detailed evaluation criteria and requirements. The rubric covers:
- Document Tools Implementation
- Function Tools Implementation  
- Agent Coordinator Implementation
- System Integration & Testing
- Code Quality & Documentation

Understanding the rubric before starting will help you meet all project requirements and excel in your submission.

## 🏗️ What You'll Build

**Final System Architecture:**
- **3 Document Tools**: Individual SEC 10-K filing analysis for Apple, Google, and Tesla
- **3 Function Tools**: Database SQL queries, real-time market data, and PII protection
- **Smart Routing**: LLM-based intelligent tool selection with automatic coordination
- **Multi-Source Synthesis**: Combining information from multiple data sources

## 📋 Getting Started

### 1. Environment Setup

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 2. Initialize Database

```bash
# Run the provided database setup script
python data/build_database.py
```

This creates a SQLite database with sample customer portfolio data that you'll integrate with your agent.

### 3. Verify Vocareum API Setup (Critical!)

**Before starting development**, verify that LlamaIndex is correctly configured for Vocareum:

```bash
# Run the Vocareum setup verification test
python tests/test_vocareum_setup_for_llama_index.py
```

This test validates:
- ✅ Environment variables are set correctly
- ✅ LlamaIndex components import successfully
- ✅ OpenAI models initialize with api_base parameter (required for Vocareum)
- ✅ All helper modules have the correct configuration

**Important**: In Vocareum environment, LlamaIndex requires explicit `api_base` parameter configuration. The test file shows you the correct pattern to use in your implementations. Review the test code to understand how to properly initialize OpenAI models with Vocareum's custom endpoint.

### 4. Project Structure

```
starter_code/
├── README.md                          # This file
├── GRADING_RUBRIC.md                  # 📊 Detailed evaluation criteria
├── requirements.txt                   # Python dependencies
├── .env.example                       # Environment template
├── build_database.py                  # Database setup (provided)
├── financial_agent_walkthrough.ipynb  # 🚧 Complete testing walkthrough
├── helper_modules/                    # 🚧 Script directory - YOUR CODE HERE
│   ├── document_tools.py              # Document processing scripts
│   ├── function_tools.py              # SQL, market data, PII scripts
│   └── agent_coordinator.py           # Multi-tool coordination scripts
├── tests/                             # Testing and validation
│   ├── test_vocareum_setup_for_llama_index.py  # Vocareum API setup verification
│   └── ... (other test files)
├── notebooks/                         # 🚧 Testing and examples
│   └── test_agent.ipynb               # Individual component testing
└── data/
    ├── financial.db                   # SQLite database (created by build_database.py)
    └── 10k_documents/                 # SEC filing PDFs (provided)
        ├── AAPL_10K_2024.pdf
        ├── GOOGL_10K_2024.pdf
        └── TSLA_10K_2024.pdf
```

## 🛠️ Implementation Guide

The three core scripts in your **script directory** (`helper_modules/`) form the foundation of your agentic system. Each script contains strategic `# YOUR CODE HERE` placeholders where you'll implement key functionality.

### Step 1: Document Tools (helper_modules/document_tools.py)
**Your Task**: Complete the DocumentToolsManager class for individual RAG systems

**Implementation Areas**:
- Complete `_configure_settings()`: Set up LlamaIndex configurations for optimal performance
- Complete `build_document_tools()`: Create individual QueryEngineTools for each company's 10-K filing

**Key Learning Goals**:
- PDF document processing with LlamaIndex
- Vector embedding and indexing strategies  
- Query engine creation for document retrieval
- Tool naming and metadata configuration

**What's Provided**:
- Class structure and method signatures
- Document loading utilities and chunking guidance
- Index creation templates with helpful comments
- Specific hints about Settings configuration

**Test Your Work**: Run the document tools test to validate your implementation

### Step 2: Function Tools (helper_modules/function_tools.py)  
**Your Task**: Complete the FunctionToolsManager class for database and market data functionality

**Implementation Areas**:
- Complete `create_function_tools()`: Build three core tools:
  - Database query tool: Natural language to SQL converter
  - Market search tool: Real-time market data fetcher
  - PII protection tool: Privacy protection system

**Key Learning Goals**:
- Natural language to SQL conversion using LLM
- Real-time API integration (Yahoo Finance)
- Privacy protection and data masking techniques
- FunctionTool creation and parameter validation

**What's Provided**:
- Database schema reference and example queries
- API integration templates with error handling patterns
- PII detection patterns and masking examples (abc@gmail.com → ***@gmail.com)
- Function structure with TODO markers for implementation

**Test Your Work**: Run the function tools test to validate each tool independently

### Step 3: Agent Coordination (helper_modules/agent_coordinator.py)
**Your Task**: Complete the AgentCoordinator class for intelligent multi-tool orchestration

**Implementation Areas**:
- Complete `_configure_settings()`: Set up LLM and embedding models with Vocareum compatibility
- Complete `_create_tools()`: Initialize document and function tools using helper modules
- Complete `_route_query()`: Implement intelligent LLM-based tool routing
- Complete `query()`: Main query processing with multi-tool coordination and result synthesis

**Key Learning Goals**:
- LLM-based intelligent tool routing and selection
- Multi-tool coordination and result synthesis
- Automatic PII detection and protection workflow
- Response formatting from multiple data sources

**What's Provided**:
- Complete class structure with helper methods
- Tool management and status tracking
- Error handling framework
- PII field detection patterns

**Test Your Work**: Run the agent coordinator test to validate routing and synthesis

### Step 4: Validation & Testing (financial_agent_walkthrough.ipynb)
**Your Task**: Once you complete the script directory, run this comprehensive walkthrough

**Testing Scenarios**:
- Individual tool functionality verification
- Multi-tool coordination examples
- PII protection validation  
- Complex financial analysis workflows

**What It Provides**:
- Complete testing framework for your implementations
- Example queries demonstrating system capabilities
- Performance validation and debugging guidance

## 📚 Learning Checkpoints

**Checkpoint 1**: Script directory foundation (helper_modules/)
- Complete `document_tools.py`: Each document tool can answer company-specific questions
- Complete `function_tools.py`: SQL tool generates valid queries, market data tool fetches prices, PII tool masks information  
- Complete `agent_coordinator.py`: Router correctly selects tools and synthesizes multi-source results

**Checkpoint 2**: Complete integration and testing
- Run the walkthrough notebook to validate your script implementations
- Verify tool coordination works across multiple data sources
- Confirm PII protection operates correctly during queries
- Demonstrate sophisticated multi-tool query capabilities

## 🎓 Success Criteria

By completion, your agent should handle queries like:
- "What are Apple's main business risks according to their 10-K filing?"
- "Show me customers who own Tesla stock and current TSLA price"
- "Compare my Google customers' holdings with GOOGL's revenue segments"
- "Analyze Tesla: customer holdings, stock price, and supply chain risks"

## 📖 Additional Resources

- [LlamaIndex Documentation](https://docs.llamaindex.ai/)
- [OpenAI API Reference](https://platform.openai.com/docs/)
- [Yahoo Finance API](https://pypi.org/project/yfinance/)
- [SQLite Documentation](https://www.sqlite.org/docs.html)

## 🚀 Ready to Build?

Start with the **script directory** (`helper_modules/`) and work through each component systematically:

1. **Begin with `document_tools.py`** - Foundation RAG systems for document analysis
2. **Continue to `function_tools.py`** - Database and market data integration  
3. **Complete `agent_coordinator.py`** - Multi-tool orchestration and routing
4. **Test with `financial_agent_walkthrough.ipynb`** - Comprehensive validation of your script implementations

The provided database, documents, and test frameworks give you a solid foundation to build upon!

**Remember**: Focus on understanding how each script component contributes to multi-tool coordination and agentic AI principles. The `# YOUR CODE HERE` sections guide you through implementing sophisticated AI agent patterns.

---

## Implementation Notes and Design Decisions

**Document tools (`document_tools.py`)**
- One vector index per filing, so a question about Tesla is answered only from Tesla's 10-K. Tools are named `AAPL_10k_filing_tool`, `GOOGL_10k_filing_tool`, `TSLA_10k_filing_tool`.
- PDFs are read with LlamaIndex's `PDFReader` (from `llama-index-readers-file`). Without it, `SimpleDirectoryReader` cannot parse the PDFs and answers become generic, which is what happened before this package was added.
- Chunks of 1,024 tokens with 200 overlap; every chunk carries company, sector, document type and fiscal year metadata; retrieval uses the top 4 chunks.
- Indexes are cached in `storage/{SYMBOL}` with a fingerprint (PDF size and date, chunk settings, embedding model, reader), so re-runs do not re-embed about 300 pages; any change triggers a rebuild.

**Function tools (`function_tools.py`)**
- `database_query_tool`: the schema given to the LLM is read from the live database, so it cannot mention tables that do not exist (the original hard-coded schema listed a `financial_metrics` table that the database does not have). The prompt also warns that `market_data` holds one row per day, so joins use the latest date instead of repeating every row 30 times.
- Generated SQL is limited to one read-only `SELECT`/`WITH` statement and runs on a read-only SQLite connection. A failed query is retried up to twice with the database error added to the prompt.
- Output format: `SQL Query`, then one row per line, then `COLUMNS: [...]`, which the coordinator uses for PII detection. Duplicate column names (e.g. `c.id, ph.id`) are kept as `id` and `id_2`.
- The schema notes tell the LLM that `current_value` is a stored valuation and that customer portfolio totals come from `customers.total_portfolio_value`.
- `finance_market_search_tool`: recognises Apple/AAPL, Tesla/TSLA and Google/Alphabet/GOOGL in the question; daily change is measured against the previous session's close (Yahoo's previous-close field, or the last daily bar dated before the current session; if neither exists the change is shown as unavailable rather than computed from the start of the 5-day window); calls the Yahoo Finance chart API with retries and back-off on rate limits; falls back to `yfinance`, then to the latest stored close in the database, clearly labelled as not real-time.
- `pii_protection_tool`: detects PII by column name (names, email, phone, address, SSN, date of birth, account numbers), matched on whole name parts so `capacity` is not treated as `city`; masks emails as `***@domain`, phones as `***-***-1234`, names as `****` (fixed length, so length is not revealed). It also masks any stored customer name, email or phone found under another alias (e.g. `first_name || ' ' || last_name AS name`), any email/phone pattern, and any literal compared with a personal column in the SQL text (e.g. `first_name = 'Zelda'`), including in error messages. A bare `name` column is treated as personal only when the query reads the `customers` table, so company names stay readable. A notice lists what was masked.

**Coordinator (`agent_coordinator.py`)**
- `_route_query` asks the LLM (`_intelligent_routing`) for every tool the question needs, validates the reply, and falls back to keyword routing (`_simple_routing`) if the reply cannot be parsed. The PII tool is never routed directly; it runs automatically on database results.
- Selected tools run in parallel (they are independent data sources). The routing prompt explains that customer data is only in the database, so a price-versus-purchase question uses the database and market tools without a 10-K tool. When a 10-K tool is selected together with other tools, a short yes/no LLM check (`_needs_filing`) confirms the question really asks for filing content (e.g. buybacks, risks, segments); the tool is dropped only on a clear NO. As a safety net, routing adds (never removes) the market tool when the question asks for a current/stock price and the database tool when it asks about customers or holdings; without this, a stored database close could be mistaken for the live price.
- Every database result, including SQL error results, goes through the PII check; results without personal data are returned unchanged.
- Numbers are not left to the LLM: before synthesis, `_compute_position_figures` calculates each holding's value at the live price and, when `purchase_price` is present, its gain or loss = (live price - purchase price) x shares, and the LLM is told to copy these exact figures. The synthesis prompt also keeps live, stored and purchase prices distinct, labels `current_value` as a stored value, and labels 10-K figures as fiscal 2024 with their stated period and assumptions.
- 10-K answers use a prompt that asks for the filing's own terminology (e.g. Apple's reportable segments are geographic) and exact periods; retrieval uses the top 6 chunks.
- PII protection fails closed: if PII columns are found but the protection tool is unavailable, the result is withheld rather than shown unmasked.
- One tool result is returned as-is; several are combined by `_synthesize_results`, which cites the source of each fact and keeps masked values masked.

**Model note**
- The code uses `gpt-3.5-turbo` and `text-embedding-ada-002` as required, with `api_base` for Vocareum in all three modules. Vocareum currently rejects `gpt-3.5-turbo` for this course key ("Model 'gpt-3.5-turbo' is not available for your organization"), so the walkthrough notebook was run with `OPENAI_LLM_MODEL=gpt-4o-mini` set in `.env`. No code change is needed to switch models.

**Testing**
- `tests/test_custom_offline.py`: 25 offline tests (scripted fake LLM, no network): SQL formatting and duplicate column names (including alias collisions), retry with error context, refusal of write statements, PII masking of rows, free text, name aliases, SQL literals and failed-query errors, company names (also when transformed) and non-PII columns left unchanged, the daily-change calculation with and without missing bars, the market-data fallback, automatic and fail-closed PII coordination, routing parsing, automatic fallback inside `_route_query`, exact gain/loss figures, the routing safety net, and the 10-K yes/no check.
- Provided tests: `tests/test_agent_coordinator.py` passes under pytest (11 tests). `tests/test_document_tools.py` is a script (`python tests/test_document_tools.py`) and passes 21/21. `tests/test_function_tools.py` cannot be loaded because the provided file is truncated (an unterminated docstring at line 742). `tests/test_vocareum_setup_for_llama_index.py` looks for `tests/helper_modules`; with `PYTHONPATH` set to the project folder and `helper_modules`, all of its checks pass.

### Running it
```bash
pip install -r requirements.txt
cp .env.example .env          # add OPENAI_API_KEY; OPENAI_API_BASE is preset for Vocareum
python data/build_database.py
python -m pytest tests/test_custom_offline.py -q
jupyter notebook financial_agent_walkthrough.ipynb
```
