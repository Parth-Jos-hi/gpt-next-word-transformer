import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from tokenizer import Tokenizer
from model import GPTLanguageModel

class LanguageModelingDataset(Dataset):
    def __init__(self, text_path, tokenizer, max_seq_len):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        with open(text_path, "r", encoding="utf-8") as f:
            text = f.read()[:450_000]

        self.tokens = tokenizer.encode(text, add_eos=True)

    def __len__(self):
        return max(0, len(self.tokens) - self.max_seq_len)

    def __getitem__(self, idx):
        chunk = self.tokens[idx : idx + self.max_seq_len + 1]

        if len(chunk) < self.max_seq_len + 1:
            chunk += [self.tokenizer.pad_id] * (
                self.max_seq_len + 1 - len(chunk)
            )

        input_ids = chunk[:-1]
        target_ids = chunk[1:]

        padding_mask = [
            1 if tok != self.tokenizer.pad_id else 0
            for tok in input_ids
        ]

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
            torch.tensor(padding_mask, dtype=torch.long),
        )
def train():
    TRAIN_PATH = r"C:\Users\pc\ML\Models\gpt_next_word_project\data\train.txt"

    tokenizer = Tokenizer()
    tokenizer.build_vocab(TRAIN_PATH)
    tokenizer.save(r"C:\Users\pc\ML\Models\gpt_next_word_project\data\vocab.json")

    dataset = LanguageModelingDataset(
        text_path=TRAIN_PATH,
        tokenizer=tokenizer,
        max_seq_len=32,
    )

    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        embed_dim=64,
        num_heads=2,
        ff_hidden_dim=128,
        num_layers=2,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    model.train()

    for epoch in range(5):
        total_loss = 0.0

        for input_ids, target_ids, padding_mask in loader:
            optimizer.zero_grad()

            logits = model(input_ids, padding_mask)

            loss = loss_fn(
                logits.view(-1, logits.size(-1)),
                target_ids.view(-1),
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch + 1} | Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "model.pt")
    print("Model saved as model.pt")
if __name__ == "__main__":
    train()
