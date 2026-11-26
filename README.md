# Financial Analyst Agent: SEC 10-K Filings, Portfolio Database and Market Data

Can one AI agent answer a financial analyst's questions by choosing between SEC filings, an internal customer database and live market prices, while protecting customer privacy?

## Key findings

- The agent coordinates six tools: three 10-K filing tools (Apple, Alphabet, Tesla), a database query tool, a market data tool and a PII protection tool.
- An LLM router picks the tools for each question. Single-source questions use one tool, and mixed questions use several, with the results combined into one answer.
- Customer names and emails returned by the database are masked automatically. Tests check that output is withheld if the protection tool is missing.
- Generated SQL is limited to read-only statements and retried if it fails.
- The customer database is sample data built by a provided script, with 10 customers. It is not real client data.

## What I did

- Built a separate vector index for each 10-K, so a company question is answered only from its own filing. Indexes use 1,024-token chunks and are cached on disk.
- Built the coordinator that routes queries, runs tools, masks PII and combines answers.
- Wrote offline tests for SQL safety, PII masking and fallbacks, plus a walkthrough notebook.

## Tools

Python, LlamaIndex, an OpenAI-compatible LLM API, SQLite, pandas, Yahoo Finance data, pytest.

## Files

| File | What it is |
|---|---|
| `starter_code/helper_modules/document_tools.py` | 10-K filing tools with per-company indexes |
| `starter_code/helper_modules/function_tools.py` | SQL, market data and PII protection tools |
| `starter_code/helper_modules/agent_coordinator.py` | Query routing, tool coordination and answer synthesis |
| `starter_code/financial_agent_walkthrough.ipynb` | Walkthrough notebook with example queries and outputs |
| `starter_code/tests/` | Test files for each module, including offline tests |
| `starter_code/data/build_database.py` | Provided script that builds the sample database |
| `starter_code/requirements.txt` | Python dependencies |

The data is NOT included in this public repo. The 10-K filings are public SEC EDGAR documents, and the sample database is built by the provided script.

## How to run

1. Install the packages in `starter_code/requirements.txt`.
2. Create a local `.env` file in `starter_code/` and add an OpenAI-compatible API key. The `.env` file is never committed.
3. Add the three 10-K PDFs under `starter_code/data/10k_documents/` and run `python data/build_database.py`.
4. Run the walkthrough notebook, or run the tests with pytest.

## About this project

Completed for the Udacity Agentic AI for Financial Services Nanodegree (passed project review, November 2026). Starter materials and project specifications belong to Udacity. The analysis and write-up are my own. See NOTICE.md. If you are a current Udacity student, do not copy this work; submitting it is a violation of the Udacity Honor Code.
