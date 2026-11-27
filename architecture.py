
import random
import numpy as np
import torch
import torch.nn as nn

def reset_random(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class SpectralCNNEncoder(nn.Module):
    def __init__(self, input_channels=1, feature_dim=128, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, feature_dim)
        )

    def forward(self, x):
        x = self.features(x)
        return self.projection(x)

class TemporalCNNEncoder(nn.Module):
    def __init__(self, input_channels=1, feature_dim=128, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1)
        )
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, feature_dim)
        )

    def forward(self, x):
        x = self.features(x)
        return self.projection(x)

class EncoderTrainingHead(nn.Module):
    def __init__(self, encoder, feature_dim=128, num_classes=2, dropout=0.3):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes)
        )

    def forward(self, x):
        features = self.encoder(x)
        return self.classifier(features)

class MSRLFeatureExtractors(nn.Module):
    def __init__(self, feature_dim=128, dropout=0.3):
        super().__init__()
        self.spectral_encoder = SpectralCNNEncoder(
            feature_dim=feature_dim,
            dropout=dropout
        )
        self.temporal_encoder = TemporalCNNEncoder(
            feature_dim=feature_dim,
            dropout=dropout
        )

    def forward(self, mel_spectrogram, waveform):
        spectral_features = self.spectral_encoder(mel_spectrogram)
        temporal_features = self.temporal_encoder(waveform)
        return spectral_features, temporal_features

def initialize_model(device=None, feature_dim=128, dropout=0.3):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MSRLFeatureExtractors(
        feature_dim=feature_dim,
        dropout=dropout
    )
    return model.to(device)
