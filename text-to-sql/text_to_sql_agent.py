"""
Text-to-SQL agent using Azure OpenAI + LangChain.
Converts natural-language business questions into validated SQL queries
against Azure Synapse / Databricks SQL Warehouse.

Includes schema injection, SQL validation, and result summarisation.
"""

from __future__ import annotations

import os
import re
from typing import Optional

from langchain_openai import AzureChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import sqlparse
import logging

logger = logging.getLogger(__name__)

AZURE_OPENAI_ENDPOINT   = os.environ["AZURE_OPENAI_ENDPOINT"]
AZURE_OPENAI_KEY        = os.environ["AZURE_OPENAI_KEY"]
AZURE_OPENAI_DEPLOYMENT = os.environ.get("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o")

SCHEMA_CONTEXT = """
Available tables in the analytics schema:

1. gold.fct_daily_sales_summary
   - order_date DATE, store_code VARCHAR, region VARCHAR, country VARCHAR
   - product_sku VARCHAR, category VARCHAR, brand VARCHAR
   - order_count INT, gross_revenue DECIMAL(18,2), net_revenue DECIMAL(18,2)
   - total_units_sold INT, gross_margin DECIMAL(10,2), year INT, month INT

2. gold.dim_customer (SCD Type 2)
   - customer_id VARCHAR, full_name VARCHAR, email VARCHAR
   - customer_segment VARCHAR (PREMIUM/STANDARD/BASIC)
   - country VARCHAR, is_current BOOLEAN
   - effective_start_date DATE, effective_end_date DATE

3. gold.dim_product
   - product_sku VARCHAR, product_name VARCHAR, category VARCHAR, brand VARCHAR
   - unit_cost DECIMAL(18,2), is_active BOOLEAN

4. gold.fct_returns
   - return_id VARCHAR, order_id VARCHAR, product_sku VARCHAR
   - return_date DATE, return_reason VARCHAR, refund_amount DECIMAL(18,2)
"""

SQL_GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert SQL analyst for a retail analytics platform.
Generate a single, valid SQL query based on the user's question.

Rules:
- Use only the tables and columns defined in the schema context
- Always use proper table aliases
- For date filters, use the 'year' and 'month' columns where appropriate
- Never use SELECT *; always list specific columns
- For aggregations, always include GROUP BY
- Add ORDER BY for ranking/top-N queries
- Return ONLY the SQL query, no explanation, no markdown code blocks

Schema:
{schema}
"""),
    ("human", "Question: {question}"),
])

RESULT_SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a data analyst. Summarise the query results in 2-3 clear sentences for a business audience."),
    ("human", "Question: {question}\n\nSQL Results:\n{results}"),
])


def get_llm(temperature: float = 0) -> AzureChatOpenAI:
    return AzureChatOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_KEY,
        azure_deployment=AZURE_OPENAI_DEPLOYMENT,
        api_version="2024-05-01-preview",
        temperature=temperature,
    )


def validate_sql(sql: str) -> tuple[bool, str]:
    """Basic SQL safety validation — block destructive statements."""
    sql_upper = sql.upper().strip()
    forbidden = ["DROP", "DELETE", "TRUNCATE", "INSERT", "UPDATE", "ALTER", "CREATE", "EXEC"]
    for keyword in forbidden:
        if re.search(rf"\b{keyword}\b", sql_upper):
            return False, f"Blocked: SQL contains forbidden keyword '{keyword}'"
    try:
        parsed = sqlparse.parse(sql)
        if not parsed:
            return False, "SQL could not be parsed"
    except Exception as exc:
        return False, f"SQL parse error: {exc}"
    return True, "valid"


def generate_sql(question: str) -> str:
    llm = get_llm(temperature=0)
    chain = (
        {"schema": lambda _: SCHEMA_CONTEXT, "question": RunnablePassthrough()}
        | SQL_GENERATION_PROMPT
        | llm
        | StrOutputParser()
    )
    raw_sql = chain.invoke(question)
    sql = re.sub(r"```sql\n?|```\n?", "", raw_sql).strip()
    return sql


def execute_and_summarise(question: str, connection_string: Optional[str] = None) -> dict:
    """
    Full Text-to-SQL flow:
    1. Generate SQL from question
    2. Validate it's safe
    3. Execute against the database
    4. Summarise results in plain English
    """
    sql = generate_sql(question)
    logger.info("Generated SQL:\n%s", sql)

    is_valid, reason = validate_sql(sql)
    if not is_valid:
        return {"error": reason, "sql": sql}

    # Execute SQL (example with pyodbc — swap for your connector)
    try:
        import pyodbc
        conn = pyodbc.connect(connection_string or os.environ["SQL_CONNECTION_STRING"])
        cursor = conn.cursor()
        cursor.execute(sql)
        columns = [col[0] for col in cursor.description]
        rows = cursor.fetchmany(50)
        results_str = "\n".join([str(dict(zip(columns, row))) for row in rows])
        conn.close()
    except Exception as exc:
        return {"error": str(exc), "sql": sql}

    llm = get_llm(temperature=0.2)
    summary_chain = (
        RESULT_SUMMARY_PROMPT
        | llm
        | StrOutputParser()
    )
    summary = summary_chain.invoke({"question": question, "results": results_str})

    return {"sql": sql, "summary": summary, "row_count": len(rows)}


if __name__ == "__main__":
    result = execute_and_summarise(
        "What are the top 5 product categories by gross revenue in the last 3 months, by region?"
    )
    print("SQL:", result.get("sql"))
    print("Summary:", result.get("summary"))
