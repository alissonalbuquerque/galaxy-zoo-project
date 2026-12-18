from .Dataset import Dataset
from torch.utils.data import DataLoader as _DataLoader

class DataLoader:

    def __init__(self):

        self.test_dataset       = Dataset('test')
        self.train_dataset      = Dataset('train')
        self.validation_dataset = Dataset('validation')

        self.test_loader = _DataLoader(
            dataset=self.test_dataset,
            batch_size=32,
            num_workers=2,
            shuffle=True,
            drop_last=False,
            persistent_workers=True
        )

        self.train_loader = _DataLoader(
            dataset=self.train_dataset,
            batch_size=32,
            num_workers=2,
            shuffle=False,
            drop_last=False,
            persistent_workers=True
        )

        self.validation_loader = _DataLoader(
            dataset=self.validation_dataset,
            batch_size=32,
            num_workers=2,
            shuffle=False,
            drop_last=False,
            persistent_workers=True
        )
