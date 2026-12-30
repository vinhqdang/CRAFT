import os
from torch.utils.data import Dataset

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False


class CRAFXWaymoDataset(Dataset):
    """
    Wrapper for Waymo Open Dataset TFRecords.
    """
    def __init__(self, data_root: str, split: str = 'train'):
        if not HAS_TF:
            raise ImportError("TensorFlow is required to parse Waymo Open Dataset TFRecords.")
        self.data_root = data_root
        self.split = split
        split_dir = os.path.join(data_root, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Waymo split directory not found: {split_dir}")
        self.record_files = sorted(
            os.path.join(split_dir, f) for f in os.listdir(split_dir) if f.endswith('.tfrecord')
        )
        if not self.record_files:
            raise FileNotFoundError(f"No .tfrecord files found in {split_dir}")

    def __len__(self):
        return len(self.record_files)

    def __getitem__(self, idx):
        raise NotImplementedError(
            "CRAFXWaymoDataset.__getitem__ requires Waymo TFRecord frame parsing."
        )
