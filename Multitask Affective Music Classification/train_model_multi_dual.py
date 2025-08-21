import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from data_loader_multi import get_dataloaders

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Attention(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.attn = nn.Linear(input_dim, 1)

    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        out = torch.sum(weights * x, dim=1)
        return out

#双LSTM
class dualLSTM(nn.Module):
    def __init__(self, mel_dim=128, chroma_dim=12, hidden_size=64, output_size=3, dropout=0.2):
        super().__init__()
        # Mel 分支
        self.lstm_mel = nn.LSTM(input_size=mel_dim, hidden_size=hidden_size,
                                batch_first=True, bidirectional=True)
        self.attn_mel = Attention(hidden_size*2)
        self.lstm_mel = nn.LSTM(input_size=mel_dim, hidden_size=hidden_size,
                                batch_first=True, bidirectional=True)
        # Chroma 分支
        self.lstm_chroma = nn.LSTM(input_size=chroma_dim, hidden_size=hidden_size,
                                   batch_first=True, bidirectional=True)
        self.attn_chroma = Attention(hidden_size*2)
        self.lstm_chroma = nn.LSTM(input_size=chroma_dim, hidden_size=hidden_size,
                                   batch_first=True, bidirectional=True)
        # 融合后全连接
        self.fc1 = nn.Linear(hidden_size*4, hidden_size*2)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size*2, output_size)

    def forward(self, x):
        # x: [batch, time_steps, features] 140维，前128是mel，后12是chroma
        mel = x[:, :, :128]
        chroma = x[:, :, 128:]

        # Mel 流
        out_mel, _ = self.lstm_mel(mel)
        attn_mel = self.attn_mel(out_mel)

        # Chroma 流
        out_chroma, _ = self.lstm_chroma(chroma)
        attn_chroma = self.attn_chroma(out_chroma)

        # 拼接两个流
        fused = torch.cat([attn_mel, attn_chroma], dim=1)
        x = self.dropout(torch.relu(self.fc1(fused)))
        out = torch.sigmoid(self.fc2(x))
        return out


def train(model, train_loader, val_loader, criterion, optimizer, epochs=50, patience=7):
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        total_loss, total_samples = 0, 0
        for x, y in train_loader:
            x, y = x.float().to(DEVICE), y.float().to(DEVICE)
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            total_samples += x.size(0)
        avg_train_loss = total_loss / total_samples

        # 验证
        model.eval()
        val_loss, val_samples = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.float().to(DEVICE), y.float().to(DEVICE)
                outputs = model(x)
                loss = criterion(outputs, y)
                val_loss += loss.item() * x.size(0)
                val_samples += x.size(0)
        avg_val_loss = val_loss / val_samples

        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "best_model_mul_2LSTM.pth")
            print("保存最佳模型为:best_model_mul_2LSTM.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("早停")
                break


if __name__ == "__main__":
    # ---------- 配置 ----------
    train_dir = r"C:\Users\YU\PycharmProjects\PythonProject\music\data\multitask_dataset\train"
    test_dir  = r"C:\Users\YU\PycharmProjects\PythonProject\music\data\multitask_dataset\test"
    label_path = r"C:\Users\YU\PycharmProjects\PythonProject\music\data\multitask_dataset\train_labels.txt"
    batch_size = 32
    hidden_size = 64
    epochs = 50
    patience = 7
    lr = 1e-3
    return_type = "fused"   # 可选 'fused', 'mel', 'chroma', 'both'

    # 根据特征类型调整 input_size
    if return_type == 'mel':
        input_size = 128
    elif return_type == 'chroma':
        input_size = 12
    else:
        input_size = 140  # fused 或 both

    print(f"使用特征: {return_type}, input_size={input_size}")

    # ---------- 数据加载 ----------
    train_loader, val_loader, test_loader = get_dataloaders(
        train_dir, test_dir, label_path, batch_size=batch_size, return_type=return_type
    )

    # ---------- 构建模型 ----------
    model = dualLSTM(mel_dim=128, chroma_dim=12, hidden_size=hidden_size, output_size=3).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # ---------- 训练 ----------
    train(model, train_loader, val_loader, criterion, optimizer, epochs=epochs, patience=patience)

    # ---------- 测试预测 ----------
    model.load_state_dict(torch.load("best_model_mul_2LSTM.pth"))
    model.eval()
    predictions = []

    with torch.no_grad():
        for x in test_loader:
            x = x.float().to(DEVICE)
            outputs = model(x)
            predictions.append(outputs.cpu().numpy())

    predictions = np.vstack(predictions)

    # ---------- 保存结果 ----------
    ids = [f"{fname}.gz" for fname in test_loader.dataset.files]
    df = pd.DataFrame(predictions, columns=["valence", "energy", "danceability"])
    df.insert(0, "Id.fused.full.npy.gz", ids)
    df.to_csv("test_predictions.csv", index=False)
    print("测试集预测保存为 test_predictions.csv")
