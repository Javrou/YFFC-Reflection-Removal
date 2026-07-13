import torch
import torch.nn.functional as F
import math


# =========================
# PSNR
# =========================
def psnr(pred, gt, max_val=1.0):
    mse = F.mse_loss(pred, gt)
    if mse == 0:
        return 100
    return 20 * torch.log10(max_val / torch.sqrt(mse))


# =========================
# SSIM（简化版）
# =========================
def ssim(pred, gt, C1=0.01**2, C2=0.03**2):
    mu_x = pred.mean()
    mu_y = gt.mean()

    sigma_x = ((pred - mu_x) ** 2).mean()
    sigma_y = ((gt - mu_y) ** 2).mean()
    sigma_xy = ((pred - mu_x) * (gt - mu_y)).mean()

    ssim_val = ((2*mu_x*mu_y + C1) * (2*sigma_xy + C2)) / \
               ((mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2))

    return ssim_val


# =========================
# MAE
# =========================
def mae(pred, gt):
    return F.l1_loss(pred, gt)

# =========================
# depth_MAE
# =========================
def depth_mae(pred, gt, eps=1e-6):

    weight = gt / (gt.mean() + eps)

    error = torch.abs(pred - gt)

    return (weight * error).mean()

# =========================
# MSE
# =========================
def mse(pred, gt, eps=1e-8):
    diff = pred - gt
    return (diff * diff).mean() + eps