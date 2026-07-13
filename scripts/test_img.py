import torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms


import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.DCUNet import DC_Unet
from models.HDRNet import unet

# =========================
# 1 设备
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# 2 transform（统一 160x128）
# =========================
transform = transforms.Compose([
    transforms.Resize((128, 160)),
    transforms.ToTensor()
])


def load_img(path):
    img = Image.open(path).convert('L')
    return transform(img).unsqueeze(0).to(device)


def show(img, title):
    plt.imshow(img.squeeze().cpu().numpy(), cmap='gray')
    plt.title(title)
    plt.axis("off")


# =========================
# 3 选择模型
# =========================
MODEL_TYPE = "DCUNet"   # "DCUNet" / "HDRNet"

if MODEL_TYPE == "DCUNet":
    model = DC_Unet()

    ckpt = "weights/dcunet_final.pth"

elif MODEL_TYPE == "HDRNet":
    model = unet()

    ckpt = "weights/hdrnet_final.pth"

else:
    raise ValueError("Unknown model")


model.load_state_dict(torch.load(ckpt, map_location=device))
model.to(device)
model.eval()


# =========================
# 4 测试图片
# =========================
highlight_path = "highlight_removal_dataset/model0050/highlight1.bmp"
gt_path = "highlight_removal_dataset/model0050/normal1.bmp"

x = load_img(highlight_path)
gt = load_img(gt_path)


# =========================
# 5 inference
# =========================
with torch.no_grad():
    pred = model(x)


# =========================
# 6 visualize
# =========================
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
show(x, "Input (highlight)")

plt.subplot(1,3,2)
show(pred, f"Prediction ({MODEL_TYPE})")

plt.subplot(1,3,3)
show(gt, "Ground Truth (normal)")

plt.tight_layout()
plt.show()