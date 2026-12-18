import torch
import pandas as pd
from PIL import Image
from pathlib import Path
from typing import Literal
from torchvision import transforms

class Dataset:
    
    def __init__(self, dataset: Literal['train', 'test', 'validation']):
        self.directory_base = Path(__file__).resolve().parent.parent
        self.output_path = {
            'refs'  : self.directory_base / 'data/datasets/refs',
            'test'  : self.directory_base / 'data/datasets/test',
            'train' : self.directory_base / 'data/datasets/train',
            'validation'  : self.directory_base / 'data/datasets/validation'
        }

        self.dataset   = dataset
        self.path_data = self.output_path[self.dataset]
        self.path_file = self.output_path['refs'] / f"{self.dataset}.csv"

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                std=[0.229, 0.224, 0.225],
                mean=[0.485, 0.456, 0.406]
            )
        ])

        self.df = pd.read_csv(self.path_file)
        
        self.ids = self.df["GalaxyID"].to_numpy()

        self.target_columns = self.df.columns[1:]


    def __len__(self):
        return len(self.ids)


    def __getitem__(self, index):

        galaxy_id = int(self.ids[index])

        target_np      = self.df.loc[self.df["GalaxyID"] == galaxy_id, self.target_columns].to_numpy(dtype="float32")
        target         = torch.tensor(target_np.squeeze(0), dtype=torch.float32)

        image_path = self.path_data / f"{galaxy_id}.jpg"
        image_file = Image.open(image_path)

        image = self.transform(image_file)

        return (image, target)

