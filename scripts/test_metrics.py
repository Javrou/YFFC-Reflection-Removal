import os
import torch
import pandas as pd
from PIL import Image
import torchvision.transforms as transforms


import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.Y_FFC_Net import YFFC
from models.DCUNet import DC_Unet
from models.HDRNet import unet
from utils.metrics import psnr, ssim, mae, depth_mae, mse

# =========================
# device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# transform（统一尺寸）
# =========================
transform = transforms.Compose([
    transforms.Resize((128, 160)),
    transforms.ToTensor()
])


def load_img(path):
    img = Image.open(path).convert('L')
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
# 加载模型
# =========================
def load_models():

    yffc = YFFC().to(device)
    yffc.load_state_dict(torch.load("weights/yffc_final.pth", map_location=device))
    yffc.eval()
    yffc = YFFCWrapper(yffc)

    dcunet = DC_Unet().to(device)
    dcunet.load_state_dict(torch.load("weights/dcunet_final.pth", map_location=device))
    dcunet.eval()

    hdrnet = unet().to(device)
    hdrnet.load_state_dict(torch.load("weights/hdrnet_final.pth", map_location=device))
    hdrnet.eval()

    return {
        "YFFC": yffc,
        "DCUNet": dcunet,
        "HDRNet": hdrnet
    }


# =========================
# 评估单张图
# =========================
"""
highlight_path = "highlight_removal_dataset/model0300/highlight3_e60.bmp"
gt_path = "highlight_removal_dataset/model0300/normal3_e60.bmp"

x = load_img(highlight_path)
gt = load_img(gt_path)
"""


# =========================
# 扫描数据集
# =========================
def get_dataset(root):

    samples = []

    for folder in sorted(os.listdir(root)):

        folder_path = os.path.join(root, folder)

        if not os.path.isdir(folder_path):
            continue

        for file in os.listdir(folder_path):

            if file.startswith("highlight") and file.endswith(".bmp"):

                highlight_path = os.path.join(folder_path, file)

                normal_file = file.replace("highlight", "normal")
                gt_path = os.path.join(folder_path, normal_file)

                if os.path.exists(gt_path):
                    samples.append((highlight_path, gt_path))

    return samples


# =========================
# 评测统计
# =========================
def evaluate_model(model, dataset):

    psnr_list = []
    ssim_list = []
    mae_list = []
    depth_mae_list = []
    mse_list = []

    for i, (x_path, y_path) in enumerate(dataset):

        x = load_img(x_path)
        y = load_img(y_path)

        with torch.no_grad():
            pred = model(x)

            psnr_list.append(psnr(pred, y).item())
            ssim_list.append(ssim(pred, y).item())
            mae_list.append(mae(pred, y).item()),
            mse_list.append(mse(pred, y).item()),
            depth_mae_list.append(depth_mae(pred, y).item())

        if i % 100 == 0:
            print(f"Processing {i}/{len(dataset)}")

    return {
        "PSNR": sum(psnr_list) / len(psnr_list),
        "SSIM": sum(ssim_list) / len(ssim_list),
        "MAE": sum(mae_list) / len(mae_list),
        "MSE": sum(mse_list) / len(mse_list),
        "DepthMAE": sum(depth_mae_list) / len(depth_mae_list)
    }


# =========================
# 主函数
# =========================
if __name__ == "__main__":

    root = "highlight_removal_dataset"

    dataset = get_dataset(root)
    print(f"Total samples: {len(dataset)}")

    models = load_models()


    results = []

    for name, model in models.items():

        print(f"\nEvaluating {name} ...")

        metrics = evaluate_model(model, dataset)

        results.append({
            "Model": name,
            "PSNR": metrics["PSNR"],
            "SSIM": metrics["SSIM"],
            "MAE": metrics["MAE"],
            "MSE": metrics["MSE"],
            "DepthMAE": metrics["DepthMAE"]
        })

    df = pd.DataFrame(results)

    print("\n===== FINAL RESULTS =====")
    print(df)

    df.to_csv("results/evaluation_results.csv", index=False)