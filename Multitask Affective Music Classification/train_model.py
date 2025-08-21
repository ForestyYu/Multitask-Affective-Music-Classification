import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from data_loader import SpectrogramDataset
import matplotlib.pyplot as plt

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 10

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        out = avg_out + max_out
        return out.view(b, c, 1, 1)


class DualCNNGenreClassifier(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        # Mel 分支
        self.mel_conv = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 4)),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 4)),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 4))
        )
        self.mel_attention = ChannelAttention(256)
        self.mel_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Chroma 分支
        self.chroma_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.chroma_attention = ChannelAttention(32)
        self.chroma_pool = nn.AdaptiveAvgPool2d((4, 4))

        # 全连接层
        fc_input_dim = (256 + 32) * 4 * 4
        self.fc = nn.Sequential(
            nn.Linear(fc_input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.6),  # 增加dropout比例
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        mel, chroma = x

        # Mel 分支
        mel = torch.as_tensor(mel, dtype=torch.float32).to(DEVICE)
        if mel.dim() == 3:
            mel = mel.unsqueeze(1)
        mel_feat = self.mel_conv(mel)
        mel_att = self.mel_attention(mel_feat)
        mel_feat = mel_feat * mel_att  # 应用注意力权重
        mel_feat = self.mel_pool(mel_feat)

        # Chroma 分支
        chroma = torch.as_tensor(chroma, dtype=torch.float32).to(DEVICE)
        if chroma.dim() == 3:
            chroma = chroma.unsqueeze(1)
        chroma_feat = self.chroma_conv(chroma)
        chroma_att = self.chroma_attention(chroma_feat)
        chroma_feat = chroma_feat * chroma_att  # 应用注意力权重
        chroma_feat = self.chroma_pool(chroma_feat)

        # 拼接两路特征
        fused = torch.cat([mel_feat, chroma_feat], dim=1)
        fused = fused.view(fused.size(0), -1)
        out = self.fc(fused)
        return out


def train_epoch(model, dataloader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x, y, _ in dataloader:
        optimizer.zero_grad()
        outputs = model(x)
        y = y.to(DEVICE)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return total_loss/total, correct/total

def validate_epoch(model, dataloader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for x, y, _ in dataloader:
            outputs = model(x)
            y = y.to(DEVICE)
            loss = criterion(outputs, y)
            total_loss += loss.item() * y.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return total_loss/total, correct/total


def main():
    BATCH_SIZE = 32
    NUM_EPOCHS = 300
    LEARNING_RATE = 0.0001

    DATA_PATH = r"C:\Users\YU\PycharmProjects\PythonProject\music\data\fma_genre_spectrograms"
    class_mapping = {
        'Rock': 'Rock', 'Psych-Rock': 'Rock', 'Indie-Rock': None, 'Post-Rock': 'Rock',
        'Psych-Folk': 'Folk', 'Folk': 'Folk', 'Metal': 'Metal', 'Punk': 'Metal',
        'Trip-Hop': 'Trip-Hop', 'Pop': 'Pop', 'Electronic': 'Electronic', 'Hip-Hop': 'Hip-Hop',
        'Classical': 'Classical', 'Blues': 'Blues', 'Chiptune': 'Electronic', 'Jazz': 'Jazz',
        'Soundtrack': None, 'International': None, 'Old-Time': None
    }

    # 创建训练集和测试集
    train_dataset = SpectrogramDataset(DATA_PATH, train=True, class_mapping=class_mapping, return_type='both')
    test_dataset = SpectrogramDataset(DATA_PATH, train=False, class_mapping=class_mapping, return_type='both')

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = DualCNNGenreClassifier(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_test_acc = 0
    patience, patience_counter = 20, 0
    train_losses, test_losses, train_accs, test_accs = [], [], [], []

    for epoch in range(1, NUM_EPOCHS + 1):
        # 训练
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)

        # 在测试集上评估
        test_loss, test_acc = validate_epoch(model, test_loader, criterion)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)

        print(
            f"Epoch {epoch} | Train Loss {train_loss:.4f}, Train Acc {train_acc:.4f} | Test Loss {test_loss:.4f}, Test Acc {test_acc:.4f}")

        # 早停策略基于测试集性能
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            patience_counter = 0
            torch.save(model.state_dict(), "best_dual_cnn_model.pth")
            print("保存最佳模型为:best_model.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"早停")
                break

    print(f"最佳模型的accuracy: {best_test_acc:.4f}")

    # 绘制曲线
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train Acc")
    plt.plot(test_accs, label="Test Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()