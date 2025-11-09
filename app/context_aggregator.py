# app/context_aggregator.py
import mysql.connector
from langchain_core.runnables import Runnable

from .normalization_service import normalize_terms

# --- Placeholder Functions (Private) ---

def _query_mysql_history(patient_id: str) -> dict:
    """
    Connects to the MySQL DB and fetches relevant longitudinal history.
    This is a placeholder. You must replace this with your real DB connection
    and targeted SQL queries. Includes test cases.
    """
    print(f"Querying MySQL for patient: {patient_id}")
    # Test Case 1: Simple Contraindication
    if patient_id == "PATIENT-004":
        return {"comorbidities": ["Congestive Cardiac Failure"], "vitals": {"blood_pressure": "155/100 mmHg"}}
    # Test Case 2: Simple Contraindication
    if patient_id == "PATIENT-001":
        return {"comorbidities": ["Asthma"], "vitals": {"blood_pressure": "165/115 mmHg"}}
    # Test Case 3: Complex Contraindication (PATIENT-005)
    if patient_id == "PATIENT-005":
        return {
            "comorbidities": ["History of Diabetes", "Asthma (diagnosed 2018)"],
            "vitals": {"blood_pressure": "145/95 mmHg"},
            "lab_results": {
                "2hr_PPBS": "150 mg/dL"
            }
        }
    
    return {"comorbidities": [], "vitals": {}, "lab_results": {}}

def _extract_transcript_entities(transcript: str) -> dict:
    """
    Uses a fine-tuned ClinicalBERT model to extract entities from the *completed* transcript.
    This is a placeholder.
    """
    print("Extracting entities from transcript...")
    # Logic to find the most likely diagnosis
    if "severe pre-eclampsia" in transcript.lower():
        diagnosis = "Severe Pre-eclampsia"
    elif "gestational diabetes" in transcript.lower():
        diagnosis = "Gestational Diabetes Mellitus"
    else:
        diagnosis = "Unknown"

    symptoms = []
    if "headache" in transcript.lower():
        symptoms.append("persistent headache")
    if "flashing lights" in transcript.lower():
        symptoms.append("flashing lights")
    
    return {"diagnosis": diagnosis, "symptoms": symptoms}

def _format_past_medical_history(context: dict) -> str:
    """Formats the DB/History data for the RAG prompt."""
    formatted_string = f"Patient ID: {context.get('patient_id', 'N/A')}\n"
    if context.get("normalized_comorbidities"):
        formatted_string += "- Normalized Comorbidities:\n"
        for item in context["normalized_comorbitidies"]:
            formatted_string += f"  - {item}\n"
    # Add any other long-term history here
    return formatted_string

def _format_current_consultation(context: dict) -> str:
    """Formats the Transcript/Current data for the RAG prompt."""
    formatted_string = f"Current Diagnosis: {context.get('current_diagnosis', 'N/A')}\n"
    
    if context.get("key_vitals"):
        formatted_string += "- Key Vitals:\n"
        for key, value in context["key_vitals"].items():
            formatted_string += f"  - {key.replace('_', ' ').title()}: {value}\n"
    
    if context.get("current_symptoms"):
        formatted_string += "- Current Symptoms:\n"
        for item in context["current_symptoms"]:
            formatted_string += f"  - {item}\n"
            
    if context.get("lab_results"):
        formatted_string += "- Lab Results:\n"
        for key, value in context["lab_results"].items():
            formatted_string += f"  - {key.replace('_', ' ').title()}: {value}\n"
            
    return formatted_string

# --- NEW Public-Facing Functions ---

def load_and_normalize_history(patient_id: str, llm: Runnable) -> str:
    """
    Called by /session/load.
    Fetches, normalizes, and formats ONLY the past medical history
    to create the "awareness" cache.
    """
    # 1. Fetch data from database
    db_data = _query_mysql_history(patient_id)
    
    # 2. Normalize Comorbidities
    raw_comorbidities = db_data.get("comorbidities", [])
    normalized_comorbidities = normalize_terms(raw_comorbidities, llm)
    
    # 3. Create past history context object
    past_history_context = {
        "patient_id": patient_id,
        "normalized_comorbidities": normalized_comorbidities
        # Add other db_data fields here if they count as 'past history'
    }
    
    # 4. Format and return the string
    return _format_past_medical_history(past_history_context)

def process_consultation_transcript(transcript: str) -> tuple[str, str]:
    """
    Called by /session/recommend.
    Processes ONLY the *completed* transcript.
    Returns the primary diagnosis (for retrieval) and the formatted context string.
    """
    # 1. Extract entities from transcript
    transcript_data = _extract_transcript_entities(transcript)
    
    # 2. Create current consultation context object
    #    (Note: In a real system, you might also fetch *new* vitals/labs here)
    current_consult_context = {
        "current_diagnosis": transcript_data.get("diagnosis", "Unknown"),
        "current_symptoms": transcript_data.get("symptoms", []),
        # "key_vitals": ... (could be fetched live)
        # "lab_results": ... (could be fetched live)
    }
    
    # 3. Format and return
    current_consultation_str = _format_current_consultation(current_consult_context)
    primary_diagnosis = current_consult_context["current_diagnosis"]
    
    return primary_diagnosis, current_consultation_str