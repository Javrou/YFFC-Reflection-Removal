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


def load_img(path):
    img = Image.open(path).convert("L")
    return transform(img).unsqueeze(0).to(device)


# =========================
# YFFC转换tensor
# =========================
class YFFCWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out["b"]


# =========================
# 3. MSE
# =========================
def mse(pred, gt):
    return ((pred - gt) ** 2).mean().item()


# =========================
# 4. tensor -> numpy
# =========================
def to_np(x):
    x = x.detach().cpu().squeeze().numpy()

    x = np.maximum(x, 0)

    x = np.clip(x, 0, 1)

    return x


# =========================
# 5. 主可视化函数
# =========================
def plot_figure(gt, inp, preds, names, mses):

    images = [inp, gt] + preds
    titles = ["Normal", "Highlight"] + names

    plt.figure(figsize=(15, 3))

    for i in range(len(images)):

        plt.subplot(1, 5, i + 1)

        img = to_np(images[i])
        plt.imshow(img, cmap='gray', vmin=0, vmax=1)
        plt.axis("off")

        # =====标题=====
        plt.title(titles[i], fontsize=12, fontweight='bold')

        # ===== MSE=====
        if i >= 2:
            plt.text(
                0.5, -0.15,
                f"MSE={mses[i-2]:.4f}",
                transform=plt.gca().transAxes,
                ha='center',
                fontsize=11,
                fontweight='bold'
            )

    plt.subplots_adjust(wspace=0.05, bottom=0.2)

    plt.show()

# =========================
# 6. main
# =========================
def main():

    # ----------- 路径 -----------
    highlight_path = "highlight_removal_dataset/model0130/highlight1.bmp"
    normal_path = "highlight_removal_dataset/model0130/normal1.bmp"

    # ----------- 数据 -----------
    gt = load_img(highlight_path)
    inp = load_img(normal_path)

    # ----------- 模型 -----------
    yffc = YFFC().to(device)
    dcunet = DC_Unet().to(device)
    hdrnet = HDRNet().to(device)

    yffc.load_state_dict(torch.load("weights/yffc_final.pth", map_location=device))
    dcunet.load_state_dict(torch.load("weights/dcunet_final.pth", map_location=device))
    hdrnet.load_state_dict(torch.load("weights/hdrnet_final.pth", map_location=device))

    yffc.eval()
    yffc = YFFCWrapper(yffc)
    dcunet.eval()
    hdrnet.eval()

    # ----------- 推理 -----------
    with torch.no_grad():
        pred_yffc = yffc(inp)
        pred_dcunet = dcunet(inp)
        pred_hdrnet = hdrnet(inp)

    preds = [pred_yffc, pred_dcunet, pred_hdrnet]
    names = ["YFFC", "DCUNet", "HDRNet"]

    # ----------- MSE -----------
    mses = [
        mse(pred_yffc, gt),
        mse(pred_dcunet, gt),
        mse(pred_hdrnet, gt)
    ]

    print("MSE:", mses)
    print("GT:", gt.min().item(), gt.max().item())
    print("YFFC:", pred_yffc.min().item(), pred_yffc.max().item())
    print("DCUNet:", pred_dcunet.min().item(), pred_dcunet.max().item())
    print("HDRNet:", pred_hdrnet.min().item(), pred_hdrnet.max().item())

    # ----------- 画图 -----------
    plot_figure(gt, inp, preds, names, mses)




if __name__ == "__main__":
    main()