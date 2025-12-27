import torch
import torch.nn as nn
import tldextract

# Vocabulary must match training exactly
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;= "
CHAR_TO_IDX = {ch: i + 2 for i, ch in enumerate(CHARS)}
CHAR_TO_IDX["[PAD]"] = 0
CHAR_TO_IDX["[CLS]"] = 1
MAX_LEN = 100

class DGAEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, nhead, num_layers, num_classes):
        super(DGAEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, MAX_LEN, embed_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=nhead, 
            dim_feedforward=512, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x) + self.pos_embedding
        x = self.transformer_encoder(x)
        return self.fc(x[:, 0, :])

class DGAClassifier:
    def __init__(self, model_path):
        self.device = torch.device("cpu")
        self.model = DGAEncoder(len(CHAR_TO_IDX), 128, 8, 3, 1)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def get_domain_only(self, url):
        # Extracts 'google.com' from 'https://sub.google.com/path'
        ext = tldextract.extract(url)
        # Combine domain and suffix (e.g., google + .com)
        return f"{ext.domain}.{ext.suffix}"

    def predict(self, raw_url):
        # 1. Extract the actual domain from the full URL
        clean_domain = self.get_domain_only(raw_url).lower()
        
        # 2. Tokenize
        tokens = [CHAR_TO_IDX["[CLS]"]]
        for char in clean_domain[:MAX_LEN-1]:
            tokens.append(CHAR_TO_IDX.get(char, 0))
        
        # 3. Pad
        tokens += [0] * (MAX_LEN - len(tokens))
        input_tensor = torch.tensor([tokens], dtype=torch.long).to(self.device)

        # 4. Infer
        with torch.inference_mode():
            output = torch.sigmoid(self.model(input_tensor)).item()
        
        is_dga = output > 0.5
        return is_dga, round(output if is_dga else 1 - output, 4), clean_domain