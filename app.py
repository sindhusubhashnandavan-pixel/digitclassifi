from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI()

# Has CORS enabled for all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = 'model.pkl'
model = None

# Loads model.pkl using joblib on startup
@app.on_event("startup")
def startup_event():
    global model
    # If model.pkl does not exist, trains and saves it automatically
    if not os.path.exists(MODEL_PATH):
        print("Model not found. Auto-training...")
        from model_train import train
        train()
    
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")

# Accepts input as JSON body
class DigitData(BaseModel):
    image_data: list # Flattened 784 element list representing 28x28 grayscale image

# Has a POST endpoint at /predict
@app.post("/predict")
async def predict(data: DigitData):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert input to numpy and reshape for prediction
        input_array = np.array(data.image_data).reshape(1, -1)
        
        # Get prediction
        prediction = int(model.predict(input_array)[0])
        
        # Get confidence (max probability across classes)
        # Assuming MLPClassifier or similar with probability support
        try:
            probabilities = model.predict_proba(input_array)[0]
            confidence = float(np.max(probabilities))
        except:
            # Fallback if the model doesn't support probabilities
            confidence = 1.0
        
        # Returns {"prediction": "<result>", "confidence": <float>}
        return {"prediction": str(prediction), "confidence": confidence}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # Deployment start command context: uvicorn app:app --host 0.0.0.0 --port 3000
    uvicorn.run(app, host="0.0.0.0", port=3000)
