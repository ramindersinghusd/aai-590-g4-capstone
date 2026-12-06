import torch
import torch.nn as nn
import torchvision.models as tvm

class RGBCNN(nn.Module):
    def __init__(self, num_classes=4, pretrained=False):
        super().__init__()
        backbone = tvm.resnet18(weights=None)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.cls_head = nn.Linear(512, num_classes)
        self.box_head = nn.Linear(512, num_classes * 4)
        self.num_classes = num_classes
    def forward(self, x):
        f = self.features(x).flatten(1)
        return self.cls_head(f), self.box_head(f).view(-1, self.num_classes, 4)

class PointNetSeg(nn.Module):
    def __init__(self, in_channels=4, num_classes=4):
        super().__init__()
        self.mlp1 = nn.Sequential(nn.Conv1d(in_channels, 64, 1), nn.ReLU())
        self.mlp2 = nn.Sequential(nn.Conv1d(64, 128, 1), nn.ReLU())
        self.head = nn.Sequential(nn.Conv1d(128 + 64, num_classes, 1))
    def forward(self, x):
        x = x.transpose(1, 2)
        f1 = self.mlp1(x)
        f2 = self.mlp2(f1)
        f_g = f2.max(dim=2, keepdim=True)[0].expand(-1, -1, f1.size(2))
        f = torch.cat([f1, f_g], dim=1)
        return self.head(f).transpose(1, 2)

class APUClassifier(nn.Module):
    def __init__(self, num_classes=2, pretrained=False):
        super().__init__()
        backbone = tvm.resnet18(weights=None)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.net = backbone
    def forward(self, x):
        return self.net(x)

class TurnaroundGRU(nn.Module):
    def __init__(self, n_milestones=8, n_static=5, hidden=64):
        super().__init__()
        self.milestone_emb = nn.Embedding(n_milestones, 16)
        self.gru = nn.GRU(16 + 2, hidden, batch_first=True)
        self.static_fc = nn.Linear(n_static, 32)
        self.head = nn.Sequential(nn.Linear(hidden + 32, 2))
    def forward(self, seq, static):
        ms_id = seq[:, :, 0].long()
        cont = seq[:, :, 1:3].float()
        x = torch.cat([self.milestone_emb(ms_id), cont], dim=-1)
        _, h = self.gru(x)
        s = self.static_fc(static)
        out = self.head(torch.cat([h.squeeze(0), s], dim=-1))
        return out[:, 0], out[:, 1]
