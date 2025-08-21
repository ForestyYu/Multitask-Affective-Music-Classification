import os
import numpy as np
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder


class PaddingTransform:
    def __init__(self, max_length, padding_value=0):
        self.max_length = max_length
        self.padding_value = padding_value

    def __call__(self, s):
        if len(s) == self.max_length:
            return s
        if len(s) > self.max_length:
            return s[:self.max_length]
        pad = np.zeros((self.max_length - s.shape[0], s.shape[1]), dtype=np.float32)
        return np.vstack((s, pad))


class LabelTransformer(LabelEncoder):
    def inverse(self, y):
        try:
            return super().inverse_transform(y)
        except:
            return super().inverse_transform([y])

    def transform(self, y):
        try:
            return super().transform(y)
        except:
            return super().transform([y])


def read_fused_spectrogram(spectrogram_file):
    spec = np.load(spectrogram_file)
    return spec.T  # 转置矩阵，使时间维度在第一维


def read_mel_spectrogram(spectrogram_file):
    spec = np.load(spectrogram_file)[:128]  # 只取前128行（梅尔频谱部分）
    return spec.T  # 转置矩阵


def read_chromagram(spectrogram_file):
    spec = np.load(spectrogram_file)[128:]  # 取128行之后的部分（色度图部分）
    return spec.T  # 转置矩阵


# PyTorch Dataset
class SpectrogramDataset(Dataset):
    def __init__(self, path, class_mapping=None, train=True, max_length=-1, return_type='fused'):
        t = 'train' if train else 'test'
        self.data_dir = os.path.join(path, t)
        label_file = os.path.join(path, f"{t}_labels.txt")
        self.files, labels = self.get_files_labels(label_file, class_mapping)
        self.return_type = return_type
        self.train = train

        self.feats_fused = [read_fused_spectrogram(os.path.join(self.data_dir, f)) for f in self.files]
        self.feats_mel = [read_mel_spectrogram(os.path.join(self.data_dir, f)) for f in self.files]
        self.feats_chroma = [read_chromagram(os.path.join(self.data_dir, f)) for f in self.files]

        self.lengths = [len(f) for f in self.feats_fused]

        if train:
            self.max_length = max(self.lengths) if max_length <= 0 else max_length
        else:
            self.max_length = max(self.lengths) if max_length <= 0 else max_length

        self.zero_pad_and_stack = PaddingTransform(self.max_length)
        self.label_transformer = LabelTransformer()

        if labels is not None and len(labels) > 0:
            self.labels = np.array(self.label_transformer.fit_transform(labels)).astype('int64')
        else:
            self.labels = None

    def get_files_labels(self, txt_file, class_mapping):
        files, labels = [], []
        with open(txt_file, 'r') as f:
            lines = f.readlines()[1:]
        for line in lines:
            parts = line.strip().split('\t')  # 按制表符分割行
            _id = parts[0].split('.')[0]  # 提取文件ID（去掉扩展名）
            npy_file = f"{_id}.fused.full.npy"  # 构建npy文件名

            if len(parts) > 1:
                label = parts[1]
                if class_mapping:
                    label = class_mapping.get(label, None)  # 获取映射后的标签
                if label is None:  # 如果映射结果为None，跳过此样本
                    continue
                files.append(npy_file)
                labels.append(label)
        return files, labels

    def __getitem__(self, idx):
        # 根据return_type返回不同类型的数据
        if self.return_type == 'fused':
            x = self.zero_pad_and_stack(self.feats_fused[idx])  # 使用融合特征
        elif self.return_type == 'mel':
            x = self.zero_pad_and_stack(self.feats_mel[idx])  # 使用梅尔特征
        elif self.return_type == 'chroma':
            x = self.zero_pad_and_stack(self.feats_chroma[idx])  # 使用色度特征
        elif self.return_type == 'both':
            # 返回梅尔和色度特征的元组
            mel = self.zero_pad_and_stack(self.feats_mel[idx])
            chroma = self.zero_pad_and_stack(self.feats_chroma[idx])
            x = (mel, chroma)
        else:
            raise ValueError("return_type must be 'fused', 'mel', 'chroma', or 'both'")

        # 获取标签，排除掉none的数据
        if self.labels is not None:
            y = self.labels[idx]
        else:
            y = -1
        length = self.lengths[idx]
        return x, y, length

    def __len__(self):
        return len(self.files)