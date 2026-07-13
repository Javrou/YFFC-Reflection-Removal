import torch
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt


import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.Y_FFC_Net import YFFC
# ----------------------
# 1. 设备
# ----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----------------------
# 2. 加载模型
# ----------------------
model = YFFC().to(device)

checkpoint_path = "weights/yffc_epoch_1.pth"
model.load_state_dict(torch.load(checkpoint_path, map_location=device))

model.eval()


# ----------------------
# 3. 图像预处理
# ----------------------
transform = transforms.Compose([
    transforms.Resize((128, 160)),
    transforms.ToTensor()
])


def load_image(path):
    img = Image.open(path).convert('L')  # 灰度图
    return transform(img)


# ----------------------
# 4. 测试一张图（单样本）
# ----------------------
highlight_path = "highlight_removal_dataset/model0050/highlight1.bmp"
gt_path = "highlight_removal_dataset/model0050/normal1.bmp"

x = load_image(highlight_path).unsqueeze(0).to(device)
gt = load_image(gt_path).unsqueeze(0).to(device)

# ----------------------
# 5. 推理
# ----------------------
with torch.no_grad():
    out = model(x)

    pred = out['b']

    # clamp
    pred = torch.clamp(pred, 0.0, 1.0)

# ----------------------
# 6. 转回图像
# ----------------------
x_img = x.squeeze().cpu().numpy()
pred_img = pred.squeeze().cpu().numpy()
gt_img = gt.squeeze().cpu().numpy()


# ----------------------
# 7. 可视化
# ----------------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Input (Highlight)")
plt.imshow(x.squeeze().cpu().numpy(), cmap='gray')

plt.subplot(1, 3, 2)
plt.title("Prediction (YFFC b)")
plt.imshow(pred_img, cmap='gray')
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Ground Truth (Normal)")
plt.imshow(gt_img, cmap='gray')
plt.axis("off")

plt.tight_layout()
plt.show()