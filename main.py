from fastapi import FastAPI
from pydantic import BaseModel
from ai.nlp_engine import SemanticTextEngine

app = FastAPI()
engine = SemanticTextEngine()


class CompareRequest(BaseModel):
    desc_lost: str
    desc_found: str


@app.post("/text-match")
def compare_text(request: CompareRequest):

    score = engine.compute_similarity_score(
        request.desc_lost,
        request.desc_found
    )

    if score >= 0.75:
        status = "Matched"
        message = "Lost item has been found"
    else:
        status = "Not Matched"
        message = "Items do not match"

    return {
        "status": status,
        "message": message,
        "confidence": round(score, 3)
    }
