"""
GlowRefiner Inference Script
NTIRE 2026 Nighttime Image Dehazing Challenge - 5th Place
"""
import os
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

from models import GlowRefiner


def load_image(path):
    """Load image and convert to tensor."""
    img = np.array(Image.open(path).convert('RGB')).astype(np.float32) / 255.0
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)


def save_image(tensor, path):
    """Save tensor as image."""
    img = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img = (img * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(img).save(path)


def inference_tta(model, img_tensor, device):
    """
    Inference with Test-Time Augmentation (4x TTA).
    Flip horizontal + vertical = 4 combinations.
    """
    results = []
    
    for flip_h in [False, True]:
        for flip_v in [False, True]:
            # Apply augmentation
            x = img_tensor.clone()
            if flip_h:
                x = torch.flip(x, dims=[3])
            if flip_v:
                x = torch.flip(x, dims=[2])
            
            # Forward
            x = x.to(device)
            with torch.no_grad():
                out = model(x)
            
            # Reverse augmentation
            if flip_v:
                out = torch.flip(out, dims=[2])
            if flip_h:
                out = torch.flip(out, dims=[3])
            
            results.append(out.cpu())
    
    # Average
    return torch.mean(torch.stack(results), dim=0)


def main():
    parser = argparse.ArgumentParser(description='GlowRefiner Inference')
    parser.add_argument('--input', type=str, required=True, help='Input directory')
    parser.add_argument('--output', type=str, required=True, help='Output directory')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/glow_refiner.pth', help='Model checkpoint')
    parser.add_argument('--channels', type=int, default=64, help='Model channels')
    parser.add_argument('--tta', action='store_true', help='Enable TTA')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    args = parser.parse_args()
    
    # Setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output, exist_ok=True)
    
    # Load model
    model = GlowRefiner(channels=args.channels)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from {args.checkpoint}")
    print(f"TTA: {args.tta}")
    
    # Get input files
    files = sorted([f for f in os.listdir(args.input) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    # Process
    for fname in tqdm(files, desc='Processing'):
        img_path = os.path.join(args.input, fname)
        img_tensor = load_image(img_path)
        
        if args.tta:
            output = inference_tta(model, img_tensor, device)
        else:
            img_tensor = img_tensor.to(device)
            with torch.no_grad():
                output = model(img_tensor)
            output = output.cpu()
        
        out_path = os.path.join(args.output, fname)
        save_image(output, out_path)
    
    print(f"Results saved to {args.output}")


if __name__ == '__main__':
    main()
