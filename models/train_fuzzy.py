# models/train_fuzzy.py
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn
from data_prep.fuzzy_dataset import FuzzyDigikalaDataset
from utils.fuzzy_mapping import FuzzyCrossEntropyLoss

class MultiHeadFuzzyModel(nn.Module):
    def __init__(self, encoder_name, num_rec=3, num_band=3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden = self.encoder.config.hidden_size
        self.rec_head = nn.Linear(hidden, num_rec)
        self.band_head = nn.Linear(hidden, num_band)
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]  # CLS token
        pooled = self.dropout(pooled)
        return self.rec_head(pooled), self.band_head(pooled)

def train():
    # 1. Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained("HooshvareLab/bert-fa-base-uncased")
    model = MultiHeadFuzzyModel("HooshvareLab/bert-fa-base-uncased").to(device)
    
    # 2. Load data (Assuming df is loaded from your CSV)
    # df = pd.read_csv('...') # You need to load your data here
    # dataset = FuzzyDigikalaDataset(df, tokenizer)
    # dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 3. Loss and Optimizer
    criterion = FuzzyCrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    # 4. Training Loop
    model.train()
    # for epoch in range(3):
    #     for batch in dataloader:
    #         input_ids = batch['input_ids'].to(device)
    #         attention_mask = batch['attention_mask'].to(device)
    #         rec_target = batch['rec_target'].to(device)
    #         band_target = batch['band_target'].to(device)
    #
    #         optimizer.zero_grad()
    #         rec_logits, band_logits = model(input_ids, attention_mask)
    #
    #         loss_rec = criterion(rec_logits, rec_target)
    #         loss_band = criterion(band_logits, band_target)
    #         total_loss = loss_rec + loss_band
    #
    #         total_loss.backward()
    #         optimizer.step()
    #         print(f"Loss: {total_loss.item()}")
    
    print("Training loop is ready. Please load your data and uncomment the loop.")

if __name__ == "__main__":
    train()