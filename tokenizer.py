import json
from collections import Counter
from pathlib import Path
## Tokenixer class (single responsibility)
class Tokenizer:
    def __init__(self):
        ## Special Tokens
        self.PAD_TOKEN = "<pad>"
        self.EOS_TOKEN = "<eos>"
        self.UNK_TOKEN = "<unk>"

        self.token_to_id = {
            self.PAD_TOKEN : 0,
            self.EOS_TOKEN : 1,
            self.UNK_TOKEN : 2,
        }
        self.id_to_token = {v:k for k,v in self.token_to_id.items()}
        self.vocab_built = False
    
    ## Vocabulary building ( from training text only )
    def build_vocab(self,text_path,min_freq=2,max_vocab_size = None):
        counter = Counter()
        with open(text_path,"r",encoding = "utf-8") as f:
            for line in f:
                tokens = self._basic_tokenize(line)
                counter.update(tokens)
        sorted_tokens = counter.most_common()
        for token,freq in sorted_tokens:
            if freq<min_freq:
                break
            if max_vocab_size is not None:
                if len(self.token_to_id)>= max_vocab_size:
                    break
            if token not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[token] = idx
                self.id_to_token[idx] = token
        self.vocab_built = True
    
    ## basic tokenization logic
    def _basic_tokenize(self,text):
        return text.strip().split()
    
    ## enocde : textt-> token ID's
    def encode(self,text,add_eos = True):
        if not self.vocab_built:
            raise RuntimeError("Vocabulary not built yet")
        tokens = self._basic_tokenize(text)
        ids = []
        for token in tokens:
            ids.append(self.token_to_id.get(token,self.token_to_id[self.UNK_TOKEN]))
        if add_eos:
            ids.append(self.token_to_id[self.EOS_TOKEN])
        return ids
    ## Decode : token ID's -> text
    def decode (self,ids,skip_special_tokens = True):
        tokens = []
        for idx in ids:
            token = self.id_to_token.get(idx,self.UNK_TOKEN)
            if skip_special_tokens and token in {
                self.PAD_TOKEN,
                self.EOS_TOKEN,
                self.UNK_TOKEN,
            }:
                continue
            tokens.append(token)
        return " ".join(tokens)
    def save (self,path):
        data = {
            "token_to_id":self.token_to_id
        }
        with open(path, "w",encoding = "utf-8") as f:
            json.dump(data,f,ensure_ascii=False,indent=2)
    def load(self,path):
        with open(path,"r",encoding = "utf-8") as f:
            data = json.load(f)
        self.token_to_id= data["token_to_id"]
        self.id_to_token = {int(v): k for k , v in self.token_to_id.items()}
        self.vocab_built = True
    ## Convenience Property
    @property
    def vocab_size(self):
        return len(self.token_to_id)

    @property
    def pad_id(self):
        return self.token_to_id[self.PAD_TOKEN]

    @property
    def eos_id(self):
        return self.token_to_id[self.EOS_TOKEN]

    @property
    def unk_id(self):
        return self.token_to_id[self.UNK_TOKEN]
