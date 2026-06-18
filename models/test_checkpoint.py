import torch

ckpt = torch.load(
    "best_val_swinana_fam.pt",
    map_location="cpu"
)

print(ckpt["cfg"])