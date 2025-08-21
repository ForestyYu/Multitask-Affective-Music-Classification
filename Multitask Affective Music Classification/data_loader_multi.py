import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd

class MultiTaskDataset(Dataset):
    def __init__(self, data_dir, label_path=None, max_length=None, return_type='fused'):
        self.data_dir = data_dir
        self.return_type = return_type
        self.files = sorted([f for f in os.listdir(data_dir) if f.endswith(".npy")])
        self.max_length = max_length

        # 标签处理
        self.labels_list = None
        if label_path is not None:
            labels = pd.read_csv(label_path)
            labels.set_index('Id', inplace=True)
            self.labels_list = []
            for f in self.files:
                file_id = int(f.split('.')[0])
                y = labels.loc[file_id, ['valence', 'energy', 'danceability']].values
                self.labels_list.append(y)

        # 如果没有指定 max_length，取数据集最大时间步
        if self.max_length is None:
            self.max_length = max([np.load(os.path.join(self.data_dir,f)).shape[1] for f in self.files])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        x = np.load(os.path.join(self.data_dir, self.files[idx]))

        # padding / 截断
        if x.shape[1] > self.max_length:
            x = x[:, :self.max_length]
        elif x.shape[1] < self.max_length:
            pad_width = self.max_length - x.shape[1]
            x = np.pad(x, ((0,0),(0,pad_width)), mode='constant', constant_values=0)

        # 根据 return_type 返回不同特征
        if self.return_type == 'fused':
            x = torch.tensor(x.T, dtype=torch.float32)
        elif self.return_type == 'mel':
            x = torch.tensor(x[:128].T, dtype=torch.float32)
        elif self.return_type == 'chroma':
            x = torch.tensor(x[128:].T, dtype=torch.float32)
        elif self.return_type == 'both':
            mel = torch.tensor(x[:128].T, dtype=torch.float32)
            chroma = torch.tensor(x[128:].T, dtype=torch.float32)
            x = torch.cat([mel, chroma], dim=1)  # 拼接
        else:
            raise ValueError("return_type需为'fused', 'mel', 'chroma', or 'both'")

        if self.labels_list is not None:
            y = torch.tensor(self.labels_list[idx], dtype=torch.float32)
            return x, y
        else:
            return x

def get_dataloaders(train_dir, test_dir, label_path, batch_size=32, val_split=0.2, return_type='fused'):
    # 训练集和验证集
    dataset = MultiTaskDataset(train_dir, label_path, return_type=return_type)
    total_size = len(dataset)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 测试集
    test_dataset = MultiTaskDataset(test_dir, return_type=return_type)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    return train_loader, val_loader, test_loader
