import torch
import torch.nn as nn

# ================= MODEL =================
class MultiModalModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Image → CNN (fixed output size = 16)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

        # EHR → MLP (32)
        self.mlp = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU()
        )

        # Text → Transformer (32)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=32, nhead=4, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, 1)

        # Signal → RNN (16)
        self.rnn = nn.RNN(input_size=1, hidden_size=16, batch_first=True)

        # Fusion (16 + 32 + 32 + 16 = 96)
        self.fc = nn.Linear(96, 2)

    def forward(self, img, ehr, text, signal):
        img_feat = self.cnn(img)
        ehr_feat = self.mlp(ehr)
        text_feat = self.transformer(text).mean(dim=1)
        _, h = self.rnn(signal)
        signal_feat = h.squeeze(0)

        fused = torch.cat(
            [img_feat, ehr_feat, text_feat, signal_feat],
            dim=1
        )
        return self.fc(fused)


# ================= RUN =================
model = MultiModalModel()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Dummy inputs
img = torch.randn(2, 3, 32, 32)
ehr = torch.randn(2, 10)
text = torch.randn(2, 5, 32)
signal = torch.randn(2, 10, 1)

output = model(img, ehr, text, signal)
print("Output:", output)
