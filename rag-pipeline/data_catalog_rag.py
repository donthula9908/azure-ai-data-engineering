"""
RAG pipeline over Unity Catalog metadata.
Lets data engineers and analysts ask natural-language questions about
available tables, columns, lineage, and ownership — without opening the UC UI.

Uses Azure OpenAI for embeddings + chat, Azure AI Search as the vector store.
"""

from __future__ import annotations

import os
from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex, SimpleField, SearchableField, SearchField,
    SearchFieldDataType, VectorSearch, HnswAlgorithmConfiguration,
    VectorSearchProfile, SemanticConfiguration, SemanticSearch,
    SemanticPrioritizedFields, SemanticField,
)
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from pyspark.sql import SparkSession
import logging

logger = logging.getLogger(__name__)

AZURE_OPENAI_ENDPOINT    = os.environ["AZURE_OPENAI_ENDPOINT"]
AZURE_OPENAI_KEY         = os.environ["AZURE_OPENAI_KEY"]
AZURE_OPENAI_DEPLOYMENT  = os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")
AZURE_EMBED_DEPLOYMENT   = os.environ.get("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large")
AZURE_SEARCH_ENDPOINT    = os.environ["AZURE_SEARCH_ENDPOINT"]
AZURE_SEARCH_KEY         = os.environ["AZURE_SEARCH_KEY"]
SEARCH_INDEX_NAME        = "unity-catalog-metadata"


def get_embeddings() -> AzureOpenAIEmbeddings:
    return AzureOpenAIEmbeddings(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_KEY,
        azure_deployment=AZURE_EMBED_DEPLOYMENT,
        api_version="2024-05-01-preview",
    )


def get_llm() -> AzureChatOpenAI:
    return AzureChatOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_KEY,
        azure_deployment=AZURE_OPENAI_DEPLOYMENT,
        api_version="2024-05-01-preview",
        temperature=0,
        max_tokens=2000,
    )


def extract_unity_catalog_metadata(
    spark: SparkSession,
    catalog: str,
    schemas: list[str] = None,
) -> list[dict]:
    """
    Extract table and column metadata from Unity Catalog to index into Azure AI Search.
    """
    docs = []
    target_schemas = schemas or [
        r.databaseName
        for r in spark.sql(f"SHOW SCHEMAS IN {catalog}").collect()
    ]

    for schema in target_schemas:
        tables = spark.sql(f"SHOW TABLES IN {catalog}.{schema}").collect()
        for table in tables:
            table_name = f"{catalog}.{schema}.{table.tableName}"
            try:
                detail = spark.sql(f"DESCRIBE DETAIL {table_name}").collect()[0]
                columns = spark.sql(f"DESCRIBE TABLE {table_name}").collect()

                col_descriptions = "\n".join([
                    f"  - {c.col_name} ({c.data_type}): {c.comment or 'no description'}"
                    for c in columns if not c.col_name.startswith("#")
                ])

                doc_text = f"""
Table: {table_name}
Format: {detail.format}
Owner: {detail.owner}
Row Count (approx): {detail.numFiles} files
Comment: {detail.description or 'no description'}

Columns:
{col_descriptions}
                """.strip()

                docs.append({
                    "id": table_name.replace(".", "_").replace("-", "_"),
                    "table_name": table_name,
                    "catalog": catalog,
                    "schema": schema,
                    "table": table.tableName,
                    "content": doc_text,
                    "owner": detail.owner or "",
                    "format": detail.format or "",
                })
            except Exception as exc:
                logger.warning("Skipping %s: %s", table_name, exc)

    logger.info("Extracted metadata for %d tables", len(docs))
    return docs


def index_metadata(docs: list[dict], embeddings: AzureOpenAIEmbeddings) -> None:
    """Embed table metadata and upsert into Azure AI Search index."""
    search_client = SearchClient(
        endpoint=AZURE_SEARCH_ENDPOINT,
        index_name=SEARCH_INDEX_NAME,
        credential=AzureKeyCredential(AZURE_SEARCH_KEY),
    )

    batch = []
    for doc in docs:
        vector = embeddings.embed_query(doc["content"])
        batch.append({**doc, "content_vector": vector})

    result = search_client.merge_or_upload_documents(batch)
    logger.info("Indexed %d documents into Azure AI Search", len(result))


def answer_catalog_question(question: str, top_k: int = 5) -> str:
    """
    RAG: embed the question, retrieve relevant table metadata,
    then use GPT-4o to answer in natural language.
    """
    embeddings = get_embeddings()
    llm = get_llm()

    query_vector = embeddings.embed_query(question)

    search_client = SearchClient(
        endpoint=AZURE_SEARCH_ENDPOINT,
        index_name=SEARCH_INDEX_NAME,
        credential=AzureKeyCredential(AZURE_SEARCH_KEY),
    )

    results = search_client.search(
        search_text=question,
        vector_queries=[{
            "kind": "vector",
            "vector": query_vector,
            "exhaustive": True,
            "fields": "content_vector",
            "k": top_k,
        }],
        select=["table_name", "content", "owner"],
        top=top_k,
    )

    context_chunks = [r["content"] for r in results]
    context = "\n\n---\n\n".join(context_chunks)

    messages = [
        SystemMessage(content=(
            "You are a data catalog assistant. Answer questions about available tables, "
            "their columns, ownership, and how to use them. Be concise and precise. "
            "If the answer is not in the provided context, say so clearly."
        )),
        HumanMessage(content=f"Context from data catalog:\n{context}\n\nQuestion: {question}"),
    ]

    response = llm.invoke(messages)
    return response.content


if __name__ == "__main__":
    # Example usage
    answer = answer_catalog_question(
        "Which tables contain customer PII data and who owns them?"
    )
    print(answer)
