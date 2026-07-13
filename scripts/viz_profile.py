import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import random

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.Y_FFC_Net import YFFC
from models.DCUNet import DC_Unet
from models.HDRNet import unet

# =========================
# 1. device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 2. preprocess
# =========================
transform = transforms.Compose([
    transforms.Resize((128, 160)),
    transforms.ToTensor()
])


def get_random_column(image):
    """
    image: [H, W]
    """
    H, W = image.shape
    col = random.randint(0, W - 1)
    return image[:, col], col

def load_img(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (160, 128))
    img = img.astype(np.float32) / 255.0
    return torch.from_numpy(img).unsqueeze(0)


def load_model(model_type, pth_path, device):
    if model_type == "YFFC":
        model = YFFC().to(device)

    elif model_type == "DCUNet":
        model = DC_Unet().to(device)

    elif model_type == "HDRNet":
        model = unet().to(device)

    else:
        return None

    model.load_state_dict(torch.load(pth_path, map_location=device))
    model.eval()

    return model


def inference(model, img, device):
    with torch.no_grad():
        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img.astype(np.float32))
        if img.dim() == 2:
            img = img.unsqueeze(0).unsqueeze(0)
        x = img.to(device)  # [1,1,H,W]
        out = model(x)

        # 兼容YFFC
        if isinstance(out, dict):
            out = out["b"] if "b" in out else list(out.values())[0]

        return out.squeeze().cpu()

def get_random_middle_column(image):
    H, W = image.shape
    start = int(W * 0.45)
    end = int(W * 0.55)
    return int(random.randint(start, end - 1))

def plot_result(input_img, gt, row=64, title="Profile"):

    inp = input_img.numpy().squeeze()
    gt = gt.numpy().squeeze()

    row = min(row, inp.shape[0] - 1)

    plt.figure(figsize=(10,4))

    # 左图
    plt.subplot(1,2,1)
    plt.imshow(inp, cmap="gray", vmin=0, vmax=1)
    plt.axis("off")

    # 右图
    plt.subplot(1,2,2)

    plt.plot(inp[row], label="highlight", linewidth=2)
    plt.plot(gt[row], label="GT-no highlight", linewidth=2)

    plt.title(title)
    plt.xlabel("Pixel position")
    plt.ylabel("Intensity")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()



def run():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ============================
    # 模式选择
    # ============================
    # mode = "YFFC"
    # mode = "DCUNet"
    mode = "HDRNet"
    # mode = "highlight"

    model_paths = {
        "YFFC": "weights/yffc_final.pth",
        "DCUNet": "weights/dcunet_final.pth",
        "HDRNet": "weights/hdrnet_final.pth"
    }

    highlight_path = "highlight_removal_dataset/model0130/highlight1.bmp"
    gt_path = "highlight_removal_dataset/model0130/normal1.bmp"

    # ============================
    # 读取图像
    # ============================
    highlight = load_img(highlight_path).squeeze()
    gt = load_img(gt_path).squeeze()

    # ============================
    # 模型输出
    # ============================
    if mode == "highlight":
        pred = highlight
    else:
        model = load_model(mode, model_paths[mode], device)
        pred = inference(model, highlight, device)

        if pred.min() < 0:
            pred = (pred + 1) / 2

        p_min = pred.min()
        p_max = pred.max()

        if (p_max - p_min) > 1e-6:
            pred = (pred - p_min) / (p_max - p_min)

        pred = pred.clamp(0, 1)

    # ============================
    # 转 numpy
    # ============================
    hl_np = highlight.detach().cpu().numpy().squeeze() * 255.0
    gt_np = gt.detach().cpu().numpy().squeeze() * 255.0
    pred_np = pred.detach().cpu().numpy().squeeze() * 255.0

    hl_np = hl_np.clip(0, 255)
    gt_np = gt_np.clip(0, 255)
    pred_np = pred_np.clip(0, 255)

    # ============================
    # 随机列剖面
    # ============================
    col = get_random_middle_column(hl_np)

    # hl_line = hl_np[:, col]
    pred_line = pred_np[:, col]
    gt_line = gt_np[:, col]

    # ============================
    # 可视化
    # ============================
    plt.figure(figsize=(10,4))

    # -------- 左图 --------
    plt.subplot(1,2,1)
    if mode == "highlight":
        show_img = hl_np
    else:
        show_img = pred_np

    plt.imshow(show_img, cmap="gray", vmin=0, vmax=255)
    plt.title(mode)
    plt.axis("off")

    plt.axvline(col, color='r', linestyle='--')

    # 右图（关键）
    plt.subplot(1, 2, 2)

    x = np.arange(gt_line.shape[0])

    plt.plot(gt_line, label="GT (normal)", linewidth=2)
    plt.plot(pred_line, label=f"{mode}", linewidth=2)

    plt.title("Gray-level Profile")
    plt.xlabel("Pixel row")
    plt.ylabel("Intensity (0–255)")
    plt.ylim(0, 255)
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# =========================================================
if __name__ == "__main__":
    run()