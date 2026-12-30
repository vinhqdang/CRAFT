from torch.utils.data import Dataset

try:
    from nuscenes.nuscenes import NuScenes
    HAS_NUSCENES = True
except ImportError:
    HAS_NUSCENES = False


class CRAFXNuScenesDataset(Dataset):
    """
    Native Wrapper for the NuScenes Dataset for CRAF-X.
    Requires `nuscenes-devkit` and a local NuScenes dataroot.
    """
    def __init__(self, data_root: str, version: str = 'v1.0-trainval', is_training: bool = True):
        if not HAS_NUSCENES:
            raise ImportError("nuscenes-devkit is required to load NuScenes data.")
        self.data_root = data_root
        self.version = version
        self.is_training = is_training
        self.nusc = NuScenes(version=version, dataroot=data_root, verbose=False)
        self.sample_tokens = [s['token'] for s in self.nusc.sample]

    def __len__(self):
        return len(self.sample_tokens)

    def __getitem__(self, idx):
        raise NotImplementedError(
            "CRAFXNuScenesDataset.__getitem__ requires camera/LiDAR projection "
            "from the local NuScenes dataroot; use CRAFXKittiDataset for the implemented loader."
        )
