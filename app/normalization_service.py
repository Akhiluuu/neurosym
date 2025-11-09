# app/normalization_service.py
from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

# Initialize the LLM once, as it's a shared resource.
# This instance is imported by app/main.py and loaded on startup.
llm = ChatOllama(model="phi3", temperature=0)

# A specialized prompt to force the LLM to act as a normalizer
# This is the FIXED prompt that prevents leaking examples.
NORMALIZE_PROMPT = """
You are a highly efficient medical terminology normalization service.
Your task is to take a list of medical terms and map each one to its single,
most common, standardized clinical term.

You must respond ONLY with a comma-separated list of the standardized terms.

Here are your mapping rules:
- "heart failure", "Congestive Cardiac Failure" -> "Congestive Heart Failure"
- "asthma", "Asthma (diagnosed 2018)" -> "Asthma"
- "diabetes", "History of Diabetes" -> "Diabetes Mellitus"

Now, process the following list.
Terms to normalize: {terms}
Standardized list:
"""

def normalize_terms(terms: list[str], llm: Runnable) -> list[str]:
    """
    Uses a *provided* LLM to normalize a list of clinical terms.
    """
    if not terms:
        return []

    print(f"Normalizing terms: {terms}")
    
    # Create the prompt for the normalization chain
    prompt = ChatPromptTemplate.from_template(NORMALIZE_PROMPT)
    
    # Define the chain
    normalization_chain = prompt | llm | StrOutputParser()
    
    # Create the input string
    terms_str = ", ".join(terms)
    
    # Invoke the chain
    response = normalization_chain.invoke({"terms": terms_str})
    
    # Process the response string back into a list
    # Added 'if term.strip()' to handle potential trailing commas or empty strings
    normalized_list = [term.strip() for term in response.split(',') if term.strip()]
    
    print(f"Normalized terms: {normalized_list}")
    return normalized_list