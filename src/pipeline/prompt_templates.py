
"""
Prompt templates for grounded research-paper question answering.
"""

from langchain_core.prompts import PromptTemplate


RAG_PROMPT_TEMPLATE = """Answer the question using only the excerpts below.
Write up to three short sentences, one fact per sentence.
Do not add explanations, citations, or outside facts.
If no excerpt answers the question, say: I could not find a direct answer in the provided documents.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}

GROUNDED ANSWER:
"""


RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=RAG_PROMPT_TEMPLATE,
)


SUMMARIZE_PROMPT_TEMPLATE = """Summarize only the supplied research-paper excerpt.
Use 3-5 concise sentences.
Do not add outside knowledge or unsupported conclusions.

TEXT:
{text}

SUMMARY:
"""

SUMMARIZE_PROMPT = PromptTemplate(
    input_variables=["text"],
    template=SUMMARIZE_PROMPT_TEMPLATE,
)


QUERY_EXPANSION_TEMPLATE = """Generate 3 alternative phrasings of the research question.
Do not answer it.
Return one alternative per line.

Original question:
{question}

Alternative phrasings:
"""

QUERY_EXPANSION_PROMPT = PromptTemplate(
    input_variables=["question"],
    template=QUERY_EXPANSION_TEMPLATE,
)
