import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.Y_FFC_Net import YFFC
from utils.dataset import HighlightDataset

# =========================================================
# 1 训练函数
# =========================================================
def train():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 2
    lr = 1e-4
    epochs = 10

    # =====================================================
    # DataLoader
    # =====================================================
    dataset = HighlightDataset("highlight_removal_dataset")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    # =====================================================
    # 模型
    # =====================================================
    model = YFFC().to(device)

    # =====================================================
    # Loss 和 Optimizer
    # =====================================================
    L1 = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # =====================================================
    # AMP
    # =====================================================
    scaler = torch.cuda.amp.GradScaler()

    # =====================================================
    # 训练
    # =====================================================
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        start_time = time.time()

        print("\n" + "=" * 60)
        print(f" Epoch [{epoch+1}/{epochs}] start")
        print("=" * 60)

        for step, data in enumerate(loader):

            if isinstance(data, dict):
                x = data["highlight"].to(device)
                y = data["normal"].to(device)

                # 中间监督
                y_e = data.get("normal_e", None)
                if y_e is not None:
                    y_e = y_e.to(device)

            else:
                x, y = data
                x = x.to(device)
                y = y.to(device)
                y_e = None

            optimizer.zero_grad()

            # -------------------------
            # AMP forward
            # -------------------------
            with torch.cuda.amp.autocast():
                out = model(x)
                pred = out['b']

                # -------------------------
                # 多目标监督
                # -------------------------
                loss_main = L1(pred, y)

                if y_e is not None:
                    loss_aux = L1(pred, y_e)
                else:
                    loss_aux = 0

                # 曝光约束
                brightness_loss = F.l1_loss(pred.mean(dim=[2,3]), y.mean(dim=[2,3]))

                # 总loss
                loss = (
                    loss_main
                    + 0.2 * loss_aux
                    + 0.02 * brightness_loss
                )

            # -------------------------
            # backward
            # -------------------------
            scaler.scale(loss).backward()

            # 防梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            # -------------------------
            # log
            # -------------------------
            if step % 10 == 0:
                print(
                    f"[Epoch {epoch+1}] Step {step}/{len(loader)} | "
                    f"Loss: {loss.item():.6f} | "
                    f"L1: {loss_main.item():.6f}"
                )

            if step % 50 == 0:
                print(f" Input shape: {x.shape}")

        avg_loss = total_loss / len(loader)
        end_time = time.time()

        print("\n" + "-" * 60)
        print(f" Epoch {epoch+1} finished")
        print(f" Avg Loss: {avg_loss:.6f}")
        print(f" Time: {end_time - start_time:.2f}s")

        torch.save(model.state_dict(), f"weights/yffc_epoch_{epoch+1}.pth")
        print(f" Saved epoch {epoch+1}")

    # 最终保存
    torch.save(model.state_dict(), "weights/yffc_final.pth")
    print(" Training complete!")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    train()