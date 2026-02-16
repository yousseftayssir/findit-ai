from fastapi import FastAPI
from pydantic import BaseModel
from ai.nlp_engine import SemanticTextEngine

app = FastAPI()
engine = SemanticTextEngine()

class TextMatchRequest(BaseModel):
    desc_lost: str
    desc_found: str

MATCH_THRESHOLD = 0.85


@app.get("/")
def home():
    return {"message": "Findit AI Module Running"}


@app.post("/text-match")
def compare_text(request: TextMatchRequest):

    score = engine.compute_similarity_score(
        request.desc_lost,
        request.desc_found
    )

    if score >= MATCH_THRESHOLD:
        return {
            "status": "Matched",
            "message": "Lost item has been found",
            "confidence": round(score, 2)
        }
    else:
        return {
            "status": "Not Matched",
            "message": "No strong similarity detected",
            "confidence": round(score, 2)
        }
