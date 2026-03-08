import torch 
import torch.nn as nn
import math



class MultiHeadAttention(nn.Module):
    def __init__(self, dmodel=512, h=8):
        super().__init__()
        assert dmodel % h == 0
        self.h = h
        self.dk = dmodel // h
        
        self.Wq = nn.Linear(dmodel, dmodel)
        self.Wk = nn.Linear(dmodel, dmodel)
        self.Wv = nn.Linear(dmodel, dmodel)
        self.Wo = nn.Linear(dmodel, dmodel)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, S, D = x.shape
        # Project → reshape → (B, h, S, dk)
        Q = self.Wq(x).view(B, S, self.h, self.dk).transpose(1, 2)
        K = self.Wk(x).view(B, S, self.h, self.dk).transpose(1, 2)
        V = self.Wv(x).view(B, S, self.h, self.dk).transpose(1, 2)
        
        # Attention scores: (B, h, S, S)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.dk)
        out = self.softmax(scores) @ V  # (B, h, S, dk)
        
        # Merge heads → (B, S, D)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.Wo(out)


    
        

    
            


x = torch.randn((1, 3, 512))

model = MultiHeadAttention()
print(model.forward(x))




            

        



        


