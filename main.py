import torch
import torch.nn as nn
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

origins = [
    "http://127.0.0.1:5500", # Common for VS Code Live Server
    "http://localhost:5500",
]
class DGAEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, nhead, num_layers, num_classes):
        super(DGAEncoder, self).__init__()
        
        # 1. Embedding Layer
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        max_len = 100
        # 2. Positional Encoding (Learned)
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        
        # 3. Transformer Encoder Stack
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=nhead, 
            dim_feedforward=512, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 4. Final Classification Head
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # x shape: [batch_size, seq_len]
        x = self.embedding(x) + self.pos_embedding
        
        # Pass through the Transformer
        x = self.transformer_encoder(x)
        
        # Take the output of the [CLS] token (first token in the sequence)
        cls_output = x[:, 0, :]
        
        # Map to Phishing vs Legit
        return self.fc(cls_output)

# --- INITIALIZATION ---
# Vocabulary must match exactly what you used during training
chars = "abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;= "
char_to_idx = {ch: i + 2 for i, ch in enumerate(chars)}
char_to_idx["[PAD]"] = 0
char_to_idx["[CLS]"] = 1

# Load the model on CPU for API hosting (cheaper/standard)
device = torch.device("cpu")
model = DGAEncoder(vocab_size=len(char_to_idx), embed_dim=128, nhead=8, num_layers=3, num_classes=1)
model.load_state_dict(torch.load("dga_transformer_weights.pt", map_location=device))
model.eval() # CRITICAL: Sets model to evaluation mode

class URLRequest(BaseModel):
    url: str

@app.post("/predict")
async def predict_dga(request: URLRequest):
    # Preprocess the incoming URL string
    url = request.url.lower()
    tokens = [1] # [CLS] token
    for char in url[:99]: # truncate to max_len - 1
        tokens.append(char_to_idx.get(char, 0))
    
    # Padding
    tokens += [0] * (100 - len(tokens))
    input_tensor = torch.tensor([tokens], dtype=torch.long).to(device)

    # Inference Mode (saves memory/time)
    with torch.inference_mode():
        output = torch.sigmoid(model(input_tensor)).item()
    
    is_dga = output > 0.5
    return {
        "url": request.url,
        "is_dga": is_dga,
        "confidence": round(output if is_dga else 1 - output, 4)
    }

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)