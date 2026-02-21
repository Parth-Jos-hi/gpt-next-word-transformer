import torch
import math
from tokenizer import Tokenizer
from model import GPTLanguageModel
## load model and Tokenizer
def load_model(checkpoint_path,vocab_path,device = "cpu"):
    tokenizer = Tokenizer()
    tokenizer.load(vocab_path)

    model = GPTLanguageModel(
        vocab_size = tokenizer.vocab_size,
        embed_dim = 128,
        num_heads = 4,
        ff_hidden_dim = 256,
        num_layers = 2,
    )
    model.load_state_dict(torch.load(checkpoint_path,map_location=device))
    model.to(device)
    model.eval()
    return model,tokenizer
## Top-p(nucleus) sampling helper
def top_p_sampling(logits,top_p=0.9):
    probs = torch.softmax(logits,dim =1)
    sorted_probs ,sorted_indices = torch.sort(probs,descending = True)
    cumulative_probs = torch.cumsum(sorted_probs,dim =1)
    mask = cumulative_probs<=top_p
    mask[...,0] = True ## always keep top token
    filtered_probs = torch.zeros_like(probs)
    filtered_probs.scatter_(1,sorted_indices,sorted_probs*mask)
    filtered_probs = filtered_probs/filtered_probs.sum(dim =1,keepdim =True)
    next_token = torch.multinomial(filtered_probs,num_samples =1)
    return next_token
## Autoregressive generation function
@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt,
    max_new_tokens=50,
    temperature = 1.0,
    top_p = 0.9,
    device = "cpu"
):
    # encode prompt
    token_ids = tokenizer.encode(prompt,add_eos = False)
    token_ids = torch.tensor(token_ids,dtype = torch.long).unsqueeze(0).to(device)
    for _ in range(max_new_tokens):
        padding_mask = (token_ids!= tokenizer.pad_id).long()
        logits = model(token_ids,padding_mask)
        logits = logits[:,-1,:]/temperature

        next_token = top_p_sampling(logits,top_p = top_p)
        if next_token.item() == tokenizer.eos_id:
            break
        token_ids = torch.cat([token_ids,next_token],dim =1)
    return tokenizer.decode(token_ids.squeeze(0).tolist())
## try generation(example)
if __name__=="__main__":
    model,tokenizer = load_model(
        checkpoint_path="model.pt",
        vocab_path="data/vocab.json",
    )
    prompt = "The meaning of life"
    output = generate_text(
        model,
        tokenizer,
        prompt,
        max_new_tokens=40,
        temperature = 0.8,
        top_p= 0.9,
    )
    print(output)