import asyncio
import os
import ssl
from typing import Any, Dict, List
import certifi
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap
from sqlalchemy.testing.suite.test_reflection import metadata

from logger import (Colors, log_error, log_header, log_info, log_success,
                    log_warning)
import requests
from functools import wraps
import warnings


warnings.filterwarnings("ignore")
load_dotenv()


# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

original_request = requests.Session.request

@wraps(original_request)
def new_request(self, method, url, **kwargs):
    if 'verify' not in kwargs:
        kwargs['verify'] = False
    return original_request(self, method, url, **kwargs)

requests.Session.request = new_request

embeddings = HuggingFaceEmbeddings(model_name="intfloat/e5-small-v2")

vectorstore = Chroma(persist_directory="chroma_db", embedding_function= embeddings)
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()

async def index_documents_async(documents: List[Document], batch_size: int = 50):
    """Process documents in batches asynchronously."""
    log_header("VECTOR STORAGE PHASE")
    log_info(
        f"📚 VectorStore Indexing: Preparing to add {len(documents)} documents to vector store",
        Colors.DARKCYAN,
    )

    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    log_info(
        f"📦 VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each"
    )

    # Process all batches concurrently
    async def add_batch(batch: List[Document], batch_num: int):
        try:
            await vectorstore.aadd_documents(batch)
            log_success(
                f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)"
            )
        except Exception as e:
            log_error(f"VectorStore Indexing: Failed to add batch {batch_num} - {e}")
            return False
        return True

    tasks = [add_batch(b,i+1) for i, b in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Count successful batches
    successful = sum(1 for result in results if result is True)

    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches processed successfully! ({successful}/{len(batches)})"
        )
    else:
        log_warning(
            f"VectorStore Indexing: Processed {successful}/{len(batches)} batches successfully"
        )

async def main():
    """Main async function to orchestrate the entire process."""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(
        "🔍 TavilyCrawl: Starting to crawl documentation from https://python.langchain.com/",
        Colors.PURPLE,
    )

    res = tavily_crawl.invoke({
        "url": "https://www.dundas.com/support/developer/samples/extensions/create-custom-export-and-delivery-providers",
        "max_depth": 5,
        "extract_depth": "advanced"
    })

    all_docs = [Document(page_content=result['raw_content'], metadata={"source": result['url']}) for result in res["results"]]
    log_success(f"TavilyCrawl: {len(all_docs)} documents found")

    log_header("DOCUMENT CHUNKING PHASE")
    log_info(
        f"✂️  Text Splitter: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlap",
        Colors.YELLOW,
    )

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splited_docs = text_splitter.split_documents(all_docs)
    log_success(
        f"Text Splitter: Created {len(splited_docs)} chunks from {len(all_docs)} documents"
    )

    await index_documents_async(splited_docs, batch_size=500)

    log_header("PIPELINE COMPLETE")
    log_success("🎉 Documentation ingestion pipeline finished successfully!")
    log_info("📊 Summary:", Colors.BOLD)
    log_info(f"   • Pages crawled: {len(res)}")
    log_info(f"   • Documents extracted: {len(all_docs)}")
    log_info(f"   • Chunks created: {len(splited_docs)}")

if __name__ == "__main__":
    asyncio.run(main())