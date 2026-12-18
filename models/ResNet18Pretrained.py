import torch
import torch.nn as nn
import numpy as np
from torchvision import models
from info.Log import Log
from pathlib import Path
from sklearn.metrics import mean_squared_error

class ResNet18Pretrained(nn.Module):

    def __init__(self, num_classes=37):
        super().__init__()

        self.directory_base    = Path(__file__).resolve().parent.parent
        self.directory_model   = self.directory_base / 'data/best_models'
        self.directory_metrics = self.directory_base / 'data/metrics'

        # Carrega a ResNet18 pré-treinada no ImageNet
        self.model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )
        
        # Fine-tuning: libera os parâmetros da rede
        for param in self.model.parameters():
            param.requires_grad = True

        # Substitui a camada de classificação original
        self.model.fc = nn.Sequential(
            nn.Linear(512, num_classes),
            nn.Sigmoid()
        )

        # Função de Error
        self.criterion = nn.MSELoss()

        # Dispositivo
        self.device = None

        # Dataloaders
        self.test_loader = None
        self.train_loader = None
        self.validation_loader = None

        # Otimizador
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": [
                        p for name, p in self.model.named_parameters()
                        if not name.startswith("fc.")
                    ],
                    "lr": 1e-5
                },
                {
                    "params": self.model.fc.parameters(),
                    "lr": 1e-4
                }
            ]
        )

        self.history = {"train_loss": [], "val_loss": []}

        self.checkpoint = None

    
    def forward(self, x):
        return self.model(x)
    

    def load_checkpoint(self):
        self.checkpoint = torch.load(
            self.directory_model / "best_resnet18.pth",
            map_location=self.device,
            weights_only=True
        )

    def train_by_epoch(self):

        self.model.to(self.device)
        self.model.train()
        
        running_loss = 0.0

        for images, targets in self.train_loader:

            images = images.to(self.device)
            targets = targets.to(self.device)

            self.optimizer.zero_grad()

            predictions = self.model(images)

            loss = self.criterion(predictions, targets)

            loss.backward()

            self.optimizer.step()

            running_loss = running_loss + loss.item() * images.size(0)
            
        return running_loss / len(self.train_loader.dataset)


    def validation(self):

        self.model.eval()

        running_loss = 0.0

        with torch.no_grad():

            for images, targets in self.validation_loader:

                images = images.to(self.device)
                targets = targets.to(self.device)

                predictions = self.model(images)

                loss = self.criterion(predictions, targets)

                running_loss = running_loss + loss.item() * images.size(0)

        return running_loss / len(self.validation_loader.dataset)

    
    def train(self, epochs=10):

        Log.divider('=')
        Log.info("Iniciando Treinamento & Validação...")

        best_val_loss = float('inf')

        for epoch in range(epochs):
            train_loss = self.train_by_epoch()
            val_loss = self.validation()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)

            Log.divider('-')
            Log.info(f'Epoch [{epoch+1}/{epochs}]')
            Log.info(f'Train Loss: {train_loss:.6f}')
            Log.info(f"Val Loss: {val_loss:.6f}")
            Log.divider('-')

            if val_loss < best_val_loss:

                best_val_loss = val_loss

                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_loss": val_loss
                }, self.directory_model / 'best_resnet18.pth')

        Log.divider('=')
        Log.info("Finalizando Treinamento & Validação!")

    def test(self):

        self.load_checkpoint()

        self.model.to(self.device)

        self.model.load_state_dict(self.checkpoint["model_state_dict"])

        self.model.eval()

        all_predictions = []
        all_targets = []

        Log.divider('=')
        Log.info("Iniciando Inferência - Teste...")
    
        with torch.no_grad():

            for images, targets in self.test_loader:

                images = images.to(self.device)

                predictions = self.model(images)

                all_predictions.append(predictions.cpu())
                all_targets.append(targets.cpu())

        targets     = torch.cat(all_targets, dim=0)
        predictions = torch.cat(all_predictions, dim=0)


        Log.divider('=')
        Log.info("Finalizando Inferência")

        np.save(
            self.directory_metrics / "predictions.npy",
            predictions.numpy()
        )

        np.save(
            self.directory_metrics / "targets.npy",
            targets.numpy()
        )

        mse = mean_squared_error(targets.numpy(), predictions.numpy())

        Log.divider('=')
        Log.info("Resultados de MSE")
        Log.info(f"MSE: {mse:.6f}")
        Log.divider('=')

        return predictions, targets
