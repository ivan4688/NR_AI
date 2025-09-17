

import argparse
import os
import re
from PIL import Image
import math
import time
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
class NumberImageDataset(Dataset):
    FNAME_RE = re.compile(r'_(\d+)\.(?:png|jpg|jpeg|bmp|tiff)$', re.I)

    def __init__(self, root_dir, transform=None, recursive=False):
        self.root_dir = root_dir
        self.transform = transform
        self.files = []
        for dirpath, dirnames, filenames in os.walk(root_dir):
            for fn in filenames:
                if re.search(r'\.(png|jpg|jpeg|bmp|tiff)$', fn, re.I):
                    full = os.path.join(dirpath, fn)
                    self.files.append(full)
            if not recursive:
                break
        if len(self.files) == 0:
            raise RuntimeError(f"No image files found in {root_dir}")
        # parse labels
        self.samples = []
        for p in self.files:
            label = self._label_from_filename(p)
            if label is None:
                m = re.search(r'_(\d+)_', os.path.basename(p))
                if m:
                    label = int(m.group(1))
            if label is None:
                continue
            if not (0 <= label <= 9999):
                continue
            self.samples.append((p, label))
        if len(self.samples) == 0:
            raise RuntimeError(f"No labeled image files found (pattern underspecified) in {root_dir}")

    @staticmethod
    def _label_from_filename(path):
        fn = os.path.basename(path)
        m = NumberImageDataset.FNAME_RE.search(fn)
        if m:
            try:
                return int(m.group(1))
            except:
                return None
        return None

    @staticmethod
    def num_to_target_array(num):
        s = str(int(num))
        if len(s) > 4:
            s = s[-4:]
        arr = [10, 10, 10, 10]
        for i, ch in enumerate(reversed(s)):
            arr[3 - i] = ord(ch) - ord('0')
        return arr

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('L')
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
            img = transforms.Normalize([0.5], [0.5])(img)
        target = torch.tensor(self.num_to_target_array(label), dtype=torch.long)
        return img, target

class SeparableConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)

class SmallNumberNet(nn.Module):
    def __init__(self, num_classes_per_pos=11):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False),  # 64x64
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )
        self.blocks = nn.Sequential(
            SeparableConvBlock(16, 24, stride=1),
            SeparableConvBlock(24, 32, stride=2),
            SeparableConvBlock(32, 32, stride=1),
            SeparableConvBlock(32, 48, stride=2),
            SeparableConvBlock(48, 64, stride=2),
            SeparableConvBlock(64, 96, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        feat = 96
        hidden = 128
        self.fc_shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat, hidden),
            nn.ReLU(inplace=True)
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, num_classes_per_pos) for _ in range(4)])

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.avgpool(x)
        x = self.fc_shared(x)
        outs = [head(x) for head in self.heads]
        return torch.stack(outs, dim=1)

def decode_output(preds):
    with torch.no_grad():
        probs = F.softmax(preds, dim=2)
        idx = probs.argmax(dim=2).cpu().numpy()
        out = []
        for row in idx:
            digits = [str(d) for d in row if d != 10]
            if len(digits) == 0:
                out.append("0")
            else:
                out.append(''.join(digits))
        return out

def target_array_to_str(tensor):
    arr = tensor.cpu().numpy().tolist()
    digits = [str(d) for d in arr if d != 10]
    if len(digits) == 0:
        return "0"
    return ''.join(digits)
def train_one_epoch(model, loader, optimizer, device, epoch, print_every=50):
    model.train()
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Train epoch {epoch}")
    for i, (imgs, targets) in pbar:
        imgs = imgs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = 0
        for p in range(4):
            loss = loss + criterion(outputs[:, p, :], targets[:, p])
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if (i % print_every) == 0:
            pbar.set_postfix({'loss': f'{total_loss/(i+1):.4f}'})
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    correct_full = 0
    total = 0
    correct_per_pos = [0,0,0,0]
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            outputs = model(imgs)
            loss = 0
            for p in range(4):
                loss += criterion(outputs[:, p, :], targets[:, p])
            total_loss += loss.item()
            preds = outputs.argmax(dim=2)
            total += imgs.size(0)
            for p in range(4):
                correct_per_pos[p] += (preds[:, p] == targets[:, p]).sum().item()
            correct_full += (preds == targets).all(dim=1).sum().item()
    avg_loss = total_loss / len(loader)
    per_pos_acc = [c/total for c in correct_per_pos]
    full_acc = correct_full / total
    return avg_loss, per_pos_acc, full_acc

def get_transforms(train=True, img_size=128):
    base = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ]
    if not train:
        return transforms.Compose(base)
    aug = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=5, translate=(0.02,0.02), scale=(0.95,1.05), shear=2, fill=0),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    return aug

def parse_args():
    p = argparse.ArgumentParser(description="Train small number recognizer (0-9999) - CPU friendly")
    p.add_argument('--data-dir', type=str, required=True, help='директория с изображениями')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--img-size', type=int, default=128)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--save', type=str, default='num_model.pt')
    p.add_argument('--jit-save', type=str, default='num_model_jit.pt')
    p.add_argument('--quantize', action='store_true', help='после тренировки')
    p.add_argument('--test-split', type=float, default=0.1, help='часть данных для валидации (0-1)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=0, help='если >0, выставит torch.set_num_threads(threads)')
    return p.parse_args()

def main():
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = torch.device('cpu')
    torch.manual_seed(args.seed)

    full_ds = NumberImageDataset(args.data_dir, transform=get_transforms(train=True, img_size=args.img_size))
    n = len(full_ds)
    n_val = max(1, int(n * args.test_split))
    n_train = n - n_val
    train_ds, val_ds = torch.utils.data.random_split(full_ds, [n_train, n_val])
    val_ds.dataset.transform = get_transforms(train=False, img_size=args.img_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=False)

    model = SmallNumberNet(num_classes_per_pos=11).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        val_loss, per_pos_acc, full_acc = evaluate(model, val_loader, device)
        scheduler.step()
        t1 = time.time()
        print(f"Epoch {epoch}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  per_pos_acc={[f'{a:.4f}' for a in per_pos_acc]}  full_acc={full_acc:.4f}  time={(t1-t0):.1f}s")
        # save best
        if full_acc > best_val:
            best_val = full_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'args': vars(args)
            }, args.save)
            print(f"  -> saved best model (full_acc={best_val:.4f}) to {args.save}")

    if args.quantize:
        print("Applying dynamic quantization (torch.quantization.quantize_dynamic on Linear).")
        model_q = torch.quantization.quantize_dynamic(
            model, {nn.Linear}, dtype=torch.qint8
        )
        qsave = args.save.replace('.pt', '_quantized.pt')
        torch.save({'model_state_dict': model_q.state_dict(), 'quantized': True}, qsave)
        print(f"Quantized model saved to {qsave}")

        try:
            example = torch.zeros(1,1,args.img_size,args.img_size)
            traced = torch.jit.trace(model_q.eval(), example)
            traced.save(args.jit_save)
            print(f"JIT traced quantized model saved to {args.jit_save}")
        except Exception as e:
            print("JIT tracing failed:", e)
    else:
        try:
            example = torch.zeros(1,1,args.img_size,args.img_size)
            traced = torch.jit.trace(model.eval(), example)
            traced.save(args.jit_save)
            print(f"JIT traced model saved to {args.jit_save}")
        except Exception as e:
            print("JIT tracing failed:", e)

    print("Training finished. Best full-match validation accuracy:", best_val)

def load_model_for_inference(model_path, device="cpu"):
    device = torch.device(device)

    try:
        model = torch.jit.load(model_path, map_location=device)
        model.eval()
        print(f"[+] TorchScript модель загружена: {model_path}")
        return model
    except Exception as e:
        print(f"[-] torch.jit.load не удался: {e}")

    try:
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(model_path, map_location=device)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt

    model = SmallNumberNet(num_classes_per_pos=11).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"[+] Чекпоинт загружен как state_dict: {model_path}")
    return model

def infer_image(model, pil_image, img_size=128, device=None):
    if device is None:
        device = torch.device('cpu')
    transform = get_transforms(train=False, img_size=img_size)
    x = transform(pil_image).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
    decoded = decode_output(out)
    return decoded[0]

if __name__ == '__main__':
    main()
