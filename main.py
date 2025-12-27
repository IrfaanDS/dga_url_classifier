from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from inference import DGAClassifier

app = FastAPI()

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Initialize the Classifier
classifier = DGAClassifier("dga_transformer_weights.pt")

class URLRequest(BaseModel):
    url: str

@app.post("/predict")
async def predict_dga(request: URLRequest):
    is_dga, confidence, extracted_domain = classifier.predict(request.url)
    
    return {
        "original_url": request.url,
        "extracted_domain": extracted_domain,
        "is_dga": is_dga,
        "confidence": confidence
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)