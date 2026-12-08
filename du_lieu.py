"""du_lieu.py – Băng chuyền dữ liệu dùng chung cho Teacher, Student Baseline và Student KD."""
import os, random
import numpy as np, pandas as pd, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T

SEED, IMG, BATCH = 42, 224, 32
KICH_THUOC_LUU = (511, 336)        # thu nhỏ trước 700×460 → 511×336, giữ tỷ lệ ảnh
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]          # chuẩn hóa theo ImageNet
SPLITS_CSV = None                  # đường dẫn splits.csv do notebook truyền vào doc_splits()


def dat_seed(s=SEED):
    """Cố định mọi nguồn ngẫu nhiên để kết quả tái lập được."""
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def doc_anh(path):
    """Mở ảnh và thu nhỏ trước về 511×336. Dùng chung cho huấn luyện và suy luận."""
    with Image.open(path) as im:
        return im.convert("RGB").resize(KICH_THUOC_LUU, Image.BICUBIC)


class XoayNgauNhien90:
    """Xoay ảnh 0°, 90°, 180° hoặc 270° ngẫu nhiên."""
    def __call__(self, x):
        return torch.rot90(x, k=random.randint(0, 3), dims=(1, 2))
    def __repr__(self):
        return "XoayNgauNhien90()"


tf_train = T.Compose([
    T.RandomResizedCrop(IMG, scale=(0.6, 1.0), ratio=(1.3, 1.75)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    T.ToTensor(), XoayNgauNhien90(), T.Normalize(MEAN, STD)])
tf_eval = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), T.Normalize(MEAN, STD)])


class BreakHisDataset(Dataset):
    def __init__(self, bang, data_root, tf, cache=None):
        self.paths = [os.path.join(data_root, p) for p in bang["rel_path"]]
        self.labels = bang["label"].tolist()                          # 0 = lành tính, 1 = ác tính
        self.tf = tf
        self.cache = cache                                            # ảnh đã nạp sẵn trong RAM (nếu có)
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, i):
        p = self.paths[i]
        im = self.cache[p] if self.cache is not None else doc_anh(p)
        return self.tf(im), self.labels[i]


def nap_cache(splits, data_root, so_luong=4):
    """Đọc và thu nhỏ toàn bộ ảnh một lần, giữ trong RAM (khoảng 4 GB, mất 2–3 phút)."""
    from concurrent.futures import ThreadPoolExecutor
    from tqdm.auto import tqdm
    paths = [os.path.join(data_root, p) for p in splits["rel_path"]]
    with ThreadPoolExecutor(so_luong) as ex:
        anh = list(tqdm(ex.map(doc_anh, paths), total=len(paths), desc="Nạp ảnh vào RAM"))
    return dict(zip(paths, anh))


def doc_splits(duong_dan):
    return pd.read_csv(duong_dan)


def trong_so_lop(splits):
    """Trọng số lớp = tổng số ảnh train / (2 × số ảnh của lớp)."""
    dem = splits.loc[splits["split"] == "train", "label"].value_counts().sort_index()
    return torch.tensor((dem.sum() / (2 * dem)).values, dtype=torch.float32)


def tao_loaders(splits, data_root, batch=BATCH, num_workers=2, cache=None):
    """Trả về {'train': ..., 'val': ..., 'test': ...}. Chỉ train mới xáo trộn và tăng cường."""
    loaders = {}
    for ten in ("train", "val", "test"):
        la_train = ten == "train"
        ds = BreakHisDataset(splits[splits["split"] == ten], data_root,
                             tf_train if la_train else tf_eval, cache)
        loaders[ten] = DataLoader(ds, batch_size=batch, shuffle=la_train, num_workers=num_workers,
                                  pin_memory=True, drop_last=la_train, persistent_workers=num_workers > 0)
    return loaders


def bo_chuan_hoa(t):
    """Đổi ảnh đã chuẩn hóa về dạng xem được (dùng khi vẽ hình)."""
    return (t * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]) \
             .clamp(0, 1).permute(1, 2, 0).numpy()
