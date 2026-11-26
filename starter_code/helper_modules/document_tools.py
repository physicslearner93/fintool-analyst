"""
Document Tools Module - Company-specific 10-K filing analysis tools

This module provides document analysis capabilities for Apple, Google, and Tesla
10-K SEC filings using LlamaIndex vector indexing for semantic search.

Each company gets its own vector index and its own QueryEngineTool
({SYMBOL}_10k_filing_tool), so the coordinator can route a question to exactly the
filing it is about instead of searching one mixed index.

Design decisions:
- Chunking: SentenceSplitter(chunk_size=1024, chunk_overlap=200). 10-K sections (risk
  factors, MD&A) are long; 1024-token chunks keep a paragraph and its heading together,
  and the overlap stops a sentence that spans two chunks from being lost.
- Retrieval: similarity_top_k=4 gives the LLM enough context for "main risks" style
  questions without flooding the prompt.
- Caching: each index is persisted under ./storage/{SYMBOL} with a fingerprint of the
  PDF (size + modified time), chunk settings and embedding model. Re-runs load the
  index from disk instead of re-embedding ~300 pages (saves time and API budget); any
  change to the PDF or settings triggers a rebuild.
"""

import json
import logging
import os
from pathlib import Path
from typing import List

# LlamaIndex imports
from llama_index.core import SimpleDirectoryReader, Settings
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import VectorStoreIndex
from llama_index.core.tools import QueryEngineTool
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# PDF text extraction. Without llama-index-readers-file, SimpleDirectoryReader cannot parse PDFs
# properly and the index is built from unreadable text, so we require the PDF reader explicitly.
try:
    from llama_index.readers.file import PDFReader
except ImportError:  # handled with a clear message in build_document_tools
    PDFReader = None

# Environment setup
from dotenv import load_dotenv
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

# Default is gpt-3.5-turbo (project requirement). Vocareum has since disabled gpt-3.5-turbo for some
# course keys ("Model 'gpt-3.5-turbo' is not available for your organization"); set OPENAI_LLM_MODEL
# (e.g. gpt-4o-mini) in .env to run with an enabled model without changing code.
LLM_MODEL = os.getenv("OPENAI_LLM_MODEL", "gpt-3.5-turbo")
EMBED_MODEL = "text-embedding-ada-002"
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 200
TOP_K = 6


class DocumentToolsManager:
    """Manager for all document analysis tools (one RAG tool per company 10-K filing)"""

    def __init__(self, companies: List[str] = None, verbose: bool = False):
        """Initialize document tools manager

        Args:
            companies: List of company symbols (default: ["AAPL", "GOOGL", "TSLA"])
            verbose: Whether to print detailed progress information
        """
        self.companies = companies if companies is not None else ["AAPL", "GOOGL", "TSLA"]
        self.verbose = verbose
        self.project_root = Path.cwd()  # Use current working directory
        self.documents_dir = self.project_root / "data" / "10k_documents"
        self.storage_dir = self.project_root / "storage"

        # Company metadata
        self.company_info = {
            "AAPL": {"name": "Apple Inc.", "sector": "Technology"},
            "GOOGL": {"name": "Alphabet Inc.", "sector": "Technology"},
            "TSLA": {"name": "Tesla Inc.", "sector": "Automotive"}
        }

        # Storage for tools
        self.document_tools = []
        self.llm = None

        self._configure_settings()

        if self.verbose:
            print("✅ Document Tools Manager Initialized")

    def _configure_settings(self):
        """Configure LlamaIndex settings with OpenAI models (Vocareum compatible).

        Sets the global Settings.llm (gpt-3.5-turbo, temperature 0 for repeatable answers)
        and Settings.embed_model (text-embedding-ada-002). Both receive api_base so
        requests made with a Vocareum key are routed to Vocareum's OpenAI endpoint.
        """
        api_base = os.getenv("OPENAI_API_BASE", "https://openai.vocareum.com/v1")
        self.llm = OpenAI(model=LLM_MODEL, temperature=0, api_base=api_base)
        Settings.llm = self.llm
        Settings.embed_model = OpenAIEmbedding(model=EMBED_MODEL, api_base=api_base)

    def _fingerprint(self, pdf_path: Path) -> dict:
        """Identify the exact inputs an index was built from (used to decide if a cached index is still valid)."""
        stat = pdf_path.stat()
        return {"pdf": pdf_path.name, "size": stat.st_size, "mtime": int(stat.st_mtime),
                "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP, "embed_model": EMBED_MODEL,
                "reader": "PDFReader"}

    def _load_or_build_index(self, company: str, pdf_path: Path, splitter: SentenceSplitter) -> VectorStoreIndex:
        """Load a cached index for this company if its fingerprint matches, otherwise build and persist it.

        Args:
            company: Ticker symbol, used for the cache folder and node metadata
            pdf_path: Path to the company's 10-K PDF
            splitter: Text splitter used to chunk the document

        Returns:
            A queryable VectorStoreIndex for the filing
        """
        persist_dir = self.storage_dir / company
        fp_file = persist_dir / "fingerprint.json"
        fingerprint = self._fingerprint(pdf_path)

        if fp_file.exists():
            try:
                if json.loads(fp_file.read_text()) == fingerprint:
                    index = load_index_from_storage(StorageContext.from_defaults(persist_dir=str(persist_dir)))
                    if self.verbose:
                        print(f"   ♻️  {company}: loaded cached index from {persist_dir}")
                    return index
            except Exception as e:  # corrupt cache: fall through and rebuild
                logger.warning(f"Cached index for {company} unusable ({e}); rebuilding")

        # 1. Load the PDF (one Document per page)
        documents = SimpleDirectoryReader(input_files=[str(pdf_path)],
                                          file_extractor={".pdf": PDFReader()}).load_data()
        if not documents:
            raise ValueError(f"No text could be extracted from {pdf_path.name}")

        # 2. Split into chunks
        nodes = splitter.get_nodes_from_documents(documents)

        # 3. Metadata travels with every chunk, so retrieved passages stay attributable
        info = self.company_info[company]
        for node in nodes:
            node.metadata.update({
                "company_symbol": company,
                "company_name": info["name"],
                "sector": info["sector"],
                "document_type": "10-K annual report",
                "fiscal_year": "2024",
            })

        # 4. Build the vector index (embeds every chunk) and persist it
        index = VectorStoreIndex(nodes, show_progress=self.verbose)
        persist_dir.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(persist_dir))
        fp_file.write_text(json.dumps(fingerprint))
        if self.verbose:
            print(f"   🧱 {company}: {len(documents)} pages -> {len(nodes)} chunks indexed")
        return index

    def build_document_tools(self):
        """Build document query engines for each company

        Process each company's 10-K filing to create a searchable vector index
        and wrap it in a QueryEngineTool for the agent to use.

        Returns:
            List of QueryEngineTool objects for document analysis
        """
        if self.verbose:
            print("📄 Building document tools...")

        # Clear existing tools first to avoid duplicates
        self.document_tools = []

        if PDFReader is None:
            raise ImportError("llama-index-readers-file is required to read the 10-K PDFs: "
                              "pip install llama-index-readers-file")

        # Text splitter for chunking documents
        splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

        for company in self.companies:
            # Determine company name for tool description
            company_name = self.company_info[company]["name"].split()[0].lower()
            if company == "GOOGL":
                company_name = "google"

            # Create tool name
            tool_name = f"{company}_10k_filing_tool"

            # Determine PDF path
            pdf_path = self.documents_dir / f"{company}_10K_2024.pdf"

            # Check if PDF exists
            if not pdf_path.exists():
                if self.verbose:
                    print(f"   ❌ PDF not found for {company}: {pdf_path}")
                logger.error(f"PDF not found for {company}: {pdf_path}")
                continue

            try:
                index = self._load_or_build_index(company, pdf_path, splitter)
                from llama_index.core import PromptTemplate
                qa_prompt = PromptTemplate(
                    "You answer questions using excerpts from " + self.company_info[company]["name"] +
                    "'s fiscal 2024 Form 10-K.\n---------------------\n{context_str}\n---------------------\n"
                    "Answer using only these excerpts and the filing's own terminology. If the filing defines "
                    "reportable segments, name them as the filing does (and mention product/service categories "
                    "separately). State periods and assumptions exactly as written. Answer only the parts of the "
                    "question that the filing covers; do not comment on current stock prices, today's market data "
                    "or our customers (other tools handle those). If the excerpts do not contain "
                    "the answer, say so.\nQuestion: {query_str}\nAnswer: ")
                query_engine = index.as_query_engine(similarity_top_k=TOP_K, text_qa_template=qa_prompt)

                full_name = self.company_info[company]["name"]
                description = (
                    f"Answers questions about {full_name} ({company}, '{company_name}') using its 2024 Form 10-K "
                    f"annual report filed with the SEC. Use it for {company_name}'s business overview, products and "
                    f"segments, risk factors, competition, supply chain, legal proceedings, management discussion, "
                    f"revenue and segment results, and other reported financial statement figures. "
                    f"Do not use it for current stock prices or for customer/portfolio data."
                )
                tool = QueryEngineTool.from_defaults(query_engine=query_engine, name=tool_name,
                                                     description=description)
                self.document_tools.append(tool)

                if self.verbose:
                    print(f"   ✅ {company} tool created: {tool_name}")

            except Exception as e:
                logger.error(f"Error building {company} tool: {e}")
                if self.verbose:
                    print(f"   ❌ Error building {company} tool: {e}")

        # Return the built tools
        return self.document_tools

    def get_tools(self):
        """Get all document tools

        Returns:
            List of QueryEngineTool objects
        """
        return self.document_tools

    def query_tool(self, tool_name: str, question: str) -> str:
        """Query a specific document tool by name

        Args:
            tool_name: Name of the tool to query
            question: Question to ask the tool

        Returns:
            String response from the tool
        """
        for tool in self.document_tools:
            if tool.metadata.name == tool_name:
                result = tool.query_engine.query(question)
                return str(result)
        return f"Tool {tool_name} not found"
