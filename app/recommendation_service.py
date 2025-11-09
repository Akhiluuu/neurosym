# app/recommendation_service.py
print("--- LOADING NEW RAG SERVICE (v3 - Stricter JSON Prompt) ---") # <-- DEBUG LINE

from typing import List
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field
from operator import attrgetter

# --- 1. Configuration ---
PERSIST_DIR = "./chroma_db"
EMBEDDING_MODEL = "mxbai-embed-large"
LLM_MODEL = "llama3"

# --- 2. Helper Functions ---
def format_docs(docs):
    """Helper function to format the retrieved documents into a single string."""
    return "\n\n".join(doc.page_content for doc in docs)

# --- 3. Pydantic Models for Chain I/O ---

class DirectRAGInput(BaseModel):
    """The standard input object for the RAG chain."""
    primary_diagnosis: str
    past_medical_history: str
    current_consultation: str

class Contraindication(BaseModel):
    medication: str = Field(description="The medication that is contraindicated.")
    reason: str = Field(description="The patient's condition (e.g., 'Asthma') that caused the contraindication.")
    rule_id: str = Field(description="The specific Rule ID (e.g., 'PE_03') that identifies this contraindication.")

class RecommendationOutput(BaseModel):
    """The structured JSON object to be returned by the LLM."""
    recommended_medication: str = Field(description="The single, final medication recommended for the patient.")
    reasoning: str = Field(description="A step-by-step reasoning trace explaining how the recommendation was reached and why others were ruled out.")
    rules_cited: List[str] = Field(description="A list of all Rule IDs (e.g., ['PE_02', 'PE_03']) used to make the decision.")
    contraindications_found: List[Contraindication] = Field(description="A list of any contraindications that were found and applied.")

# --- 4. Main RAG Chain Definition ---
def load_recommendation_chain() -> Runnable:
    """
    Loads and constructs the full RAG chain.
    This function is called once by main.py on startup.
    """
    
    # 1. Initialize Embeddings and Vector Store
    print("Loading embedding model and vector store...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
    
    # 2. Create Retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    print("Retriever initialized.")

    # 3. Initialize the Output Parser
    parser = JsonOutputParser(pydantic_object=RecommendationOutput)

    # 4. --- NEW: Define a System Prompt ---
    # This system prompt is a powerful instruction that forces the LLM
    # to behave correctly.
    system_prompt = """
    You are an expert clinical decision support system. Your task is to provide a medication recommendation
    formatted as a JSON object. You MUST follow these rules:
    
    1.  Analyze 'PAST MEDICAL HISTORY' to find all contraindications.
    2.  Analyze 'CURRENT CONSULTATION' to find the diagnosis.
    3.  Find the rules in 'CONTEXT' for that diagnosis.
    4.  Create a recommendation, ruling out any drugs based on the contraindications from 'PAST MEDICAL HISTORY'.
    5.  You MUST respond with ONLY the JSON object. Do not add any introductory text,
        conversation, or preamble. Your entire response must be the JSON.
    """

    # 5. --- NEW: Define a simpler User Prompt ---
    # We moved all the instructions to the system prompt.
    template = """
    {format_instructions}

    CONTEXT (Clinical Guidelines):
    {context}

    ---
    PAST MEDICAL HISTORY (for Contraindications):
    {past_medical_history}

    ---
    CURRENT CONSULTATION (for Diagnosis):
    {current_consultation}
    """
    
    # Create the prompt, injecting the format instructions
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", template)
    ]).partial(format_instructions=parser.get_format_instructions())


    # 6. Initialize the main LLM
    print("Initializing main reasoning LLM (Llama3)...")
    # We pass the prompt to the ChatOllama constructor
    # so it can be used as a system-level instruction.
    llm = ChatOllama(model=LLM_MODEL, temperature=0)

    # 7. Construct the RAG Chain using LCEL
    chain_input_mapper = {
        "context": attrgetter("primary_diagnosis") | retriever | format_docs,
        "past_medical_history": attrgetter("past_medical_history"),
        "current_consultation": attrgetter("current_consultation")
    }
    
    rag_chain = (
        chain_input_mapper
        | prompt  # The dictionary is passed to the prompt
        | llm     # The prompt is passed to the LLM
        | parser  # <-- The LLM's string output is parsed into JSON
    )
    
    print("RAG recommendation chain (Llama3) loaded.")
    return rag_chain