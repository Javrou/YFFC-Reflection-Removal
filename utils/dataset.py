import os
import re
import cv2
import torch
from torch.utils.data import Dataset


class HighlightDataset(Dataset):
    def __init__(self, root):
        super().__init__()

        self.root = root
        self.samples = []

        for folder in os.listdir(root):
            folder_path = os.path.join(root, folder)

            if not os.path.isdir(folder_path):
                continue

            for fname in os.listdir(folder_path):
                if "highlight" in fname and fname.endswith(".bmp"):
                    self.samples.append((folder_path, fname))

    def __len__(self):
        return len(self.samples)

    def read_img(self, path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)

        img = cv2.resize(img, (160, 128))

        img = img.astype("float32") / 255.0
        img = torch.from_numpy(img).unsqueeze(0)
        return img

    def __getitem__(self, idx):

        folder, fname = self.samples[idx]

        # -------------------------
        # 解析曝光
        # -------------------------
        match = re.search(r"e\d+", fname)
        exposure = match.group() if match else None

        # -------------------------
        # highlight
        # -------------------------
        highlight_path = os.path.join(folder, fname)

        # normal (GT)
        base = os.path.splitext(fname)[0]
        base = base.replace("highlight", "normal")
        base = base.split("_")[0]

        normal_name = base + ".bmp"
        normal_path = os.path.join(folder, normal_name)

        # normal_e（中间监督）
        if exposure:
            normal_e_name = base + f"_{exposure}.bmp"
            normal_e_path = os.path.join(folder, normal_e_name)
        else:
            normal_e_path = normal_path

        # -------------------------
        # load
        # -------------------------
        highlight = self.read_img(highlight_path)
        normal = self.read_img(normal_path)
        normal_e = self.read_img(normal_e_path)

        return {
            "highlight": highlight,
            "normal": normal,
            "normal_e": normal_e
        }