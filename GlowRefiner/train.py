"""
GlowRefiner Training Script
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
from tqdm import tqdm

from models import GlowRefiner


class RefineDataset(Dataset):
    """Dataset for training GlowRefiner on dehazed-GT pairs."""
    
    def __init__(self, dehazed_dir, gt_dir, patch_size=256):
        self.dehazed_dir = dehazed_dir
        self.gt_dir = gt_dir
        self.patch_size = patch_size
        self.files = sorted([f for f in os.listdir(dehazed_dir) if f.endswith('.png')])
    
    def __len__(self):
        return len(self.files) * 40  # Oversample
    
    def __getitem__(self, idx):
        idx = idx % len(self.files)
        
        # Load images
        dehazed = np.array(Image.open(os.path.join(self.dehazed_dir, self.files[idx])).convert('RGB')).astype(np.float32) / 255.0
        gt_name = self.files[idx].replace('_NTHazy', '_GT')
        gt = np.array(Image.open(os.path.join(self.gt_dir, gt_name)).convert('RGB')).astype(np.float32) / 255.0
        
        H, W = dehazed.shape[:2]
        
        # Random crop
        if H > self.patch_size and W > self.patch_size:
            rh = np.random.randint(0, H - self.patch_size)
            rw = np.random.randint(0, W - self.patch_size)
            dehazed = dehazed[rh:rh+self.patch_size, rw:rw+self.patch_size]
            gt = gt[rh:rh+self.patch_size, rw:rw+self.patch_size]
        
        # Random augmentation
        if np.random.rand() > 0.5:
            dehazed, gt = dehazed[:, ::-1].copy(), gt[:, ::-1].copy()
        if np.random.rand() > 0.5:
            dehazed, gt = dehazed[::-1].copy(), gt[::-1].copy()
        if np.random.rand() > 0.5:
            k = np.random.choice([1, 2, 3])
            dehazed, gt = np.rot90(dehazed, k).copy(), np.rot90(gt, k).copy()
        
        return (torch.from_numpy(dehazed).permute(2, 0, 1).float(),
                torch.from_numpy(gt).permute(2, 0, 1).float())


def ssim_loss(x, y, window_size=11):
    """Compute SSIM loss."""
    C1, C2 = 0.01**2, 0.03**2
    pad = window_size // 2
    
    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=pad)
    
    sigma_x = F.avg_pool2d(x**2, window_size, stride=1, padding=pad) - mu_x**2
    sigma_y = F.avg_pool2d(y**2, window_size, stride=1, padding=pad) - mu_y**2
    sigma_xy = F.avg_pool2d(x*y, window_size, stride=1, padding=pad) - mu_x*mu_y
    
    ssim_map = ((2*mu_x*mu_y + C1) * (2*sigma_xy + C2)) / ((mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2))
    return ssim_map.mean()


def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Dataset
    dataset = RefineDataset(args.dehazed_dir, args.gt_dir, args.patch_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                       num_workers=args.num_workers, pin_memory=True)
    
    # Model
    model = GlowRefiner(channels=args.channels).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    # Training
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_loss = float('inf')
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        
        for dehazed, gt in tqdm(loader, desc=f'Epoch {epoch}/{args.epochs}'):
            dehazed, gt = dehazed.to(device), gt.to(device)
            
            out = model(dehazed)
            
            # Loss
            l1 = F.l1_loss(out, gt)
            l2 = F.mse_loss(out, gt)
            ssim = 1 - ssim_loss(out, gt)
            loss = l1 + 0.1 * l2 + 0.1 * ssim
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        avg_loss = total_loss / len(loader)
        print(f'Epoch {epoch}, Loss: {avg_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.6f}')
        
        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'best.pth'))
            print(f'  Saved best model')
    
    # Save final
    torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'final.pth'))
    print(f'Training complete. Best loss: {best_loss:.4f}')


def main():
    parser = argparse.ArgumentParser(description='Train GlowRefiner')
    parser.add_argument('--dehazed_dir', type=str, required=True, help='Dehazed images directory')
    parser.add_argument('--gt_dir', type=str, required=True, help='Ground truth directory')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--channels', type=int, default=64, help='Model channels')
    parser.add_argument('--patch_size', type=int, default=256, help='Training patch size')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--epochs', type=int, default=80, help='Training epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4, help='Data loader workers')
    args = parser.parse_args()
    
    train(args)


if __name__ == '__main__':
    main()
