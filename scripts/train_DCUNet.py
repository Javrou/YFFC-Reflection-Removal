import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.DCUNet import DC_Unet
from utils.dataset import HighlightDataset

def train():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 2
    lr = 1e-4
    epochs = 10

    dataset = HighlightDataset("highlight_removal_dataset")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )

    model = DC_Unet().to(device)

    criterion = nn.L1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(epochs):

        model.train()
        total_loss = 0
        start_time = time.time()

        print(f"\n[DCUNet] Epoch {epoch+1}/{epochs}")

        for step, batch in enumerate(loader):

            x = batch["highlight"].to(device)
            y = batch["normal"].to(device)

            optimizer.zero_grad()

            pred = model(x)

            loss = criterion(pred, y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if step % 10 == 0:
                print(
                    f"[DCUNet] Step {step}/{len(loader)} | "
                    f"Loss: {loss.item():.6f}"
                )

            if step % 50 == 0:
                print(f"[DCUNet] Input shape: {x.shape}")

            avg_loss = total_loss / len(loader)

            print("\n" + "-" * 60)
            print(f"[DCUNet] Epoch {epoch + 1} finished")
            print(f"Avg Loss: {avg_loss:.6f}")
            print(f"Time: {time.time() - start_time:.2f}s")

            torch.save(model.state_dict(), f"weights/dcunet_epoch_{epoch + 1}.pth")
            print(f"[DCUNet] Saved checkpoint")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    train()