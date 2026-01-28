import torch
import numpy as np

class YoloInference:
    def __init__(self, model_path, device):
        self.device = torch.device(device)
        self.model = torch.load(model_path, map_location=self.device)
        self.model.eval()

    def preprocess(self, tile):
        tile = tile[:3] / 255.0
        tensor = torch.from_numpy(tile).float()
        return tensor.unsqueeze(0).to(self.device)

    def run(self, tile):
        tensor = self.preprocess(tile)
        with torch.no_grad():
            return self.model(tensor)