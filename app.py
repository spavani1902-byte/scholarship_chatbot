import os
import requests
from urllib.parse import quote_plus

import gradio as gr

from langchain.tools import tool
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


# ==========================
# API KEYS
# ==========================
import os

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")



# ==========================
# LLM
# ==========================

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=GROQ_API_KEY,
    temperature=0.3,
    max_tokens=300,
)


# ==========================
# LOAD PDF
# ==========================

PDF_PATH = "scholarship_info.pdf"

loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

print(f"Loaded {len(documents)} page(s).")


# ==========================
# SPLIT DOCUMENT
# ==========================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=200,
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks.")


# ==========================
# EMBEDDINGS
# ==========================

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GEMINI_API_KEY,
)


# ==========================
# VECTOR DATABASE
# ==========================

vector_store = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings,
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

print("FAISS Vector Store Ready.")
# ==========================
# PDF SEARCH TOOL
# ==========================

@tool
def scholarship_pdf_search(query: str) -> str:
    """
    Search the uploaded scholarship PDF and answer only from it.
    """

    try:
        docs = retriever.invoke(query)

        if not docs:
            return "No relevant information found in the scholarship PDF."

        passages = []
        sources = []

        for d in docs:
            file_name = d.metadata.get("source", "Unknown PDF").split("/")[-1]
            page = d.metadata.get("page", 0) + 1

            passages.append(d.page_content)

            source = f"{file_name} (Page {page})"
            if source not in sources:
                sources.append(source)

        context = "\n\n".join(passages)

        prompt = f"""
You are a Scholarship Assistant.

Use ONLY the information given below.

Context:
{context}

Question:
{query}

Rules:
1. Answer ONLY from the context.
2. Never use your own knowledge.
3. If the answer is not available, reply exactly:
"The information is not available in the provided PDF."
4. Keep the answer concise.
"""

        response = llm.invoke(prompt)
        answer = response.content

        answer += "\n\n📄 Sources Used:\n"

        for s in sources:
            answer += f"• {s}\n"

        return answer

    except Exception as e:
        return f"Error: {e}"


# ==========================
# OPTIONAL WEB SEARCH
# ==========================

@tool
def web_search_simple(query: str, num_results: int = 5) -> str:
    """
    Search Google using SerpAPI.
    """

    if not SERPAPI_API_KEY:
        return "SERPAPI_API_KEY not configured."

    url = (
        "https://serpapi.com/search.json?"
        f"engine=google&q={quote_plus(query)}"
        f"&api_key={SERPAPI_API_KEY}"
        f"&num={num_results}"
    )

    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()

        data = response.json()

        results = []

        for item in data.get("organic_results", [])[:num_results]:

            title = item.get("title", "")
            snippet = item.get("snippet", "")
            link = item.get("link", "")

            results.append(
                f"Title: {title}\n"
                f"Snippet: {snippet}\n"
                f"Link: {link}"
            )

        if not results:
            return "No web results found."

        return "\n\n------------------------\n\n".join(results)

    except Exception as e:
        return f"Web Search Error: {e}"


# ==========================
# REGISTER TOOLS
# ==========================

llm_with_tools = llm.bind_tools(
    [
        scholarship_pdf_search,
        web_search_simple,
    ]
)
# ==========================
# PROCESS USER QUERY
# ==========================

def process_query(user_question):
    """
    Process the user's question.
    1. Search the uploaded PDF.
    2. If not found, search the web (optional).
    """

    if not user_question.strip():
        return "Please enter a question."

    # Search the PDF first
    pdf_answer = scholarship_pdf_search.invoke({"query": user_question})

    # If PDF doesn't contain the answer, optionally search the web
    if "The information is not available in the provided PDF." in pdf_answer:

        if SERPAPI_API_KEY:

            web_results = web_search_simple.invoke(
                {"query": user_question}
            )

            prompt = f"""
You are a Scholarship Assistant.

The uploaded PDF does not contain the requested information.

Use ONLY the web search results below.

Web Results:
{web_results}

Question:
{user_question}

Rules:
1. Answer only from the web results.
2. Do not invent information.
3. Mention that the answer is from web sources.
"""

            response = llm.invoke(prompt)

            return (
                response.content
                + "\n\n🌐 Source: Web Search (SerpAPI)"
            )

    return pdf_answer


# ==========================
# GRADIO UI
# ==========================

iface = gr.Interface(
    fn=process_query,

    inputs=gr.Textbox(
        label="Ask a Scholarship Question",
        placeholder="Example: What is the eligibility criteria?",
        lines=2,
    ),

    outputs=gr.Textbox(
        label="Answer",
        lines=12,
    ),

    title="🎓 Scholarship Agent",

    description="""
Ask questions about the uploaded scholarship PDF.
If the answer isn't found in the PDF, the assistant can search the web.
""",

    examples=[
        ["What is the eligibility?"],
        ["What documents are required?"],
        ["What is the last date?"],
        ["What are the scholarship benefits?"],
        ["Top scholarships in Hyderabad"],
    ],
)


# ==========================
# START APP
# ==========================


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))

    iface.launch(
        server_name="0.0.0.0",
        server_port=port,
        share=False
    )