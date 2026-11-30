import torch
import torch.nn as nn
import math

class ClassEmbedder(nn.Module):
    def __init__(self, embed_dim, n_classes=1000, cond_drop_rate=0.1):
        super().__init__()
        
        # TODO (SOLVED): implement the class embeddering layer for CFG using nn.Embedding
        # One row per class plus one extra row for the "unconditional" class
        self.embedding = nn.Embedding(n_classes + 1, embed_dim)
        self.cond_drop_rate = cond_drop_rate
        self.num_classes = n_classes

    def forward(self, x):
        b = x.shape[0]
        
        if self.cond_drop_rate > 0 and self.training:
            # TODO (SOLVED): implement class drop with unconditional class
            # Each label is replaced by the uncond index with prob cond_drop_rate
            drop = torch.rand(b, device=x.device) < self.cond_drop_rate
            x = torch.where(drop, torch.full_like(x, self.num_classes), x)
        
        # TODO (SOLVED): get embedding: N, embed_dim
        # Look up each label's vector: [N] -> [N, embed_dim]
        c = self.embedding(x)
        return c