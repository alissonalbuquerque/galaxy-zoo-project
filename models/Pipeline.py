from .ResNet18Pretrained import ResNet18Pretrained as ResNet18Baseline
from .DataLoader import DataLoader
from .Dataset import Dataset
from .Nvidia import Nvidia

class Pipeline:

    def __init__(self):
        self.nvidia            = Nvidia()
        self.device            = self.nvidia.gpu_device()

        self.dataloader        = DataLoader()
        self.test_loader       = self.dataloader.test_loader
        self.train_loader      = self.dataloader.train_loader
        self.validation_loader = self.dataloader.validation_loader

    def nvidia_info(self):
        self.nvidia.info()

    def resnet18_run_train(self):
        model = ResNet18Baseline(num_classes=37)
        model.device = self.device
        model.train_loader = self.train_loader
        model.validation_loader = self.validation_loader

        model.train(epochs=10)

    def resnet18_run_test(self):
        model = ResNet18Baseline(num_classes=37)
        model.device = self.device
        model.test_loader = self.test_loader

        model.test()
