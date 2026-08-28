import torch
from torch.utils.data import Dataset


class MLP_Dataset(Dataset):
    
    def __init__(self, feat_df, x, y):
        self.x = x
        self.y = y
        self.aoa = torch.tensor(feat_df["AoA"].values, dtype=torch.float32)
        
        # map: Wing_ID -> max AoA
        last_aoa_map = feat_df.groupby("Wing_ID")["AoA"].max().astype(float).to_dict()

        # per-row Wing_ID aligned with x/y
        wing_ids = feat_df["Wing_ID"].tolist()

        # build one last_aoa value per sample
        self.last_aoa = torch.tensor(
            [last_aoa_map[int(w)] for w in wing_ids],
            dtype=torch.float32
        )
        super().__init__()
        
    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.aoa[idx], self.last_aoa[idx]