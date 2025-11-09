# app/main.py
print("--- LOADING NEW MAIN.PY (v2.1 - Fixed Clear Session) ---") # <-- DEBUG LINE

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from contextlib import asynccontextmanager
import time
import uuid # For session IDs

# Import the specific functions, models, and instances
from .context_aggregator import (
    load_and_normalize_history,
    process_consultation_transcript
)
from .recommendation_service import (
    load_recommendation_chain,
    DirectRAGInput
)
from .normalization_service import llm as normalization_llm

# This is our simple in-memory "awareness" cache
# It will store { "session_id": "past_medical_history_string" }
patient_sessions = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- Startup ---
    # Load all expensive models into the app's state on startup
    print("Server startup: Loading models...")
    
    # 1. Load the RAG (Llama3) Chain
    app.state.rag_chain = load_recommendation_chain()
    
    # 2. Load the Normalization (Phi3) LLM
    app.state.normalization_llm = normalization_llm
    
    print("Models loaded successfully.")
    
    yield
    
    # --- Shutdown ---
    print("Server shutdown: Clearing model cache...")
    app.state.rag_chain = None
    app.state.normalization_llm = None
    patient_sessions.clear()

app = FastAPI(lifespan=lifespan)

# --- API Request Body Models ---

class LoadSessionRequest(BaseModel):
    """Input for creating the "awareness" session"""
    patient_id: str

class RecommendRequest(BaseModel):
    """Input for getting a recommendation from an "aware" session"""
    session_id: str
    consultation_transcript: str

# --- THIS IS THE FIX ---
class ClearSessionRequest(BaseModel):
    """Input for clearing a session from the cache."""
    session_id: str
# --- END OF FIX ---


# --- API Endpoints ---

@app.post("/session/load")
async def load_patient_session(request: LoadSessionRequest, http_request: Request):
    """
    Step 1: Creates the "awareness".
    Loads a patient's history, normalizes it, and caches it.
    Returns a session_id to access this "awareness".
    """
    try:
        print(f"\nReceived request to load patient: {request.patient_id}")
        
        # 1. Get the pre-loaded normalization LLM
        norm_llm = http_request.app.state.normalization_llm
        
        # 2. Call the aggregator to get the *past history*
        past_medical_history_str = load_and_normalize_history(
            patient_id=request.patient_id,
            llm=norm_llm
        )
        
        # 3. Create a new, unique session ID
        session_id = str(uuid.uuid4())
        
        # 4. Store the patient's history in our cache
        patient_sessions[session_id] = past_medical_history_str
        print(f"Session created: {session_id}")
        
        # 5. Return the ID and the data we loaded
        return {
            "session_id": session_id,
            "patient_history_loaded": past_medical_history_str
        }

    except Exception as e:
        print(f"Error loading session: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/session/recommend")
async def get_session_recommendation(request: RecommendRequest, http_request: Request):
    """
    Step 2: Uses the "awareness".
    Takes a session_id and a new transcript, and returns a recommendation.
    """
    try:
        print(f"\nReceived recommendation request for session: {request.session_id}")
        
        # 1. Retrieve the cached "awareness" (past history)
        past_medical_history_str = patient_sessions.get(request.session_id)
        
        if not past_medical_history_str:
            print(f"Error: Session ID {request.session_id} not found in cache.")
            raise HTTPException(status_code=404, detail="Session not found or expired. Please /session/load again.")
        
        print("Session found. Processing transcript...")
        # 2. Process the *new* consultation transcript
        primary_diagnosis, current_consultation_str = process_consultation_transcript(
            transcript=request.consultation_transcript
        )
        
        if primary_diagnosis == "Unknown":
            raise HTTPException(status_code=400, detail="Could not determine a diagnosis from the transcript.")

        print(f"Transcript processed. Primary diagnosis: {primary_diagnosis}")
        
        # 3. Run the RAG engine
        rag_chain = http_request.app.state.rag_chain
        
        rag_input = DirectRAGInput(
            primary_diagnosis=primary_diagnosis,
            past_medical_history=past_medical_history_str, # <-- From cache
            current_consultation=current_consultation_str # <-- From new transcript
        )
        
        response = rag_chain.invoke(rag_input)
        
        return {
            "session_id": request.session_id,
            "recommendation": response, # This will now be a JSON object
            "metadata": {
                "primary_diagnosis_used": primary_diagnosis
            }
        }

    except Exception as e:
        print(f"Error during recommendation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/session/clear")
# --- THIS IS THE FIX ---
async def clear_patient_session(request: ClearSessionRequest):
# --- END OF FIX ---
    """
    (Utility) Clears a specific patient session from the cache.
    """
    if request.session_id in patient_sessions:
        del patient_sessions[request.session_id]
        print(f"Cleared session: {request.session_id}")
        return {"status": "cleared", "session_id": request.session_id}
    else:
        print(f"Error: Attempted to clear non-existent session {request.session_id}")
        raise HTTPException(status_code=404, detail="Session not found.")