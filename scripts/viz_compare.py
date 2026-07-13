import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms


import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.Y_FFC_Net import YFFC
from models.DCUNet import DC_Unet
from models.HDRNet import unet as HDRNet

# =========================
# 1. 设备
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 2. 图像预处理
# =========================
transform = transforms.Compose([
    transforms.Resize((128, 160)),
    transforms.ToTensor()
])


def load_img(path):
    img = Image.open(path).convert("L")
    return transform(img).unsqueeze(0).to(device)


class YFFCWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out["b"]


# =========================
# 3. 误差图
# =========================
def error_map(pred, gt):
    return torch.abs(pred - gt).squeeze().cpu().numpy()


def normalize(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


# =========================
# 4. 可视化函数
# =========================
def plot_hist(images, names):

    plt.figure(figsize=(8, 5))

    for img, name in zip(images, names):
        arr = img.squeeze().cpu().numpy().flatten()

        plt.hist(arr, bins=100, alpha=0.4, label=name, density=True)

    plt.title("Intensity Distribution Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.show()


# =========================
# 5. 主对比函数
# =========================
def plot_results(x, gt, preds, names):

    plt.figure(figsize=(15, 6))

    # input
    plt.subplot(2, 3, 1)
    plt.title("Input Highlight")
    plt.imshow(x.squeeze().cpu().numpy(), cmap="gray")
    plt.axis("off")

    # GT
    plt.subplot(2, 3, 2)
    plt.title("Ground Truth")
    plt.imshow(gt.squeeze().cpu().numpy(), cmap="gray")
    plt.axis("off")

    for i, (pred, name) in enumerate(zip(preds, names)):

        pred_img = pred.squeeze().cpu().numpy()
        err = error_map(pred, gt)

        pred_img_n = normalize(pred_img)
        err_n = normalize(err)

        # prediction
        plt.subplot(2, 3, 3 + i)
        plt.title(f"{name}")
        plt.imshow(pred_img_n, cmap="gray")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    # =========================
    # error map
    # =========================
    for pred, name in zip(preds, names):
        err = normalize(error_map(pred, gt))

        plt.figure(figsize=(3, 3))
        plt.title(f"{name} Error Map")
        plt.imshow(err, cmap="jet")
        plt.axis("off")
        plt.show()

    # =========================
    # histogram
    # =========================
    plot_hist(
        [x, gt] + preds,
        ["Input", "GT"] + names
    )


# =========================
# 6. main
# =========================
def main():

    highlight_path = "highlight_removal_dataset/model0001/highlight3.bmp"
    gt_path = "highlight_removal_dataset/model0001/normal3.bmp"

    x = load_img(highlight_path)
    gt = load_img(gt_path)

    yffc = YFFC().to(device)
    dcunet = DC_Unet().to(device)
    hdrnet = HDRNet().to(device)

    yffc.load_state_dict(torch.load("weights/yffc_epoch_1.pth", map_location=device))
    dcunet.load_state_dict(torch.load("weights/dcunet_epoch_1.pth", map_location=device))
    hdrnet.load_state_dict(torch.load("weights/hdrnet_epoch_1.pth", map_location=device))

    yffc.eval()
    yffc = YFFCWrapper(yffc)
    dcunet.eval()
    hdrnet.eval()

    with torch.no_grad():
        pred1 = yffc(x)
        pred2 = dcunet(x)
        pred3 = hdrnet(x)

    preds = [pred1, pred2, pred3]
    names = ["YFFC", "DCUNet", "HDRNet"]

    plot_results(x, gt, preds, names)


if __name__ == "__main__":
    main()