

import argparse
import os
import re
import time
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# -------------------------
# Dataset
# -------------------------
class NumberImageDataset(Dataset):
    FNAME_RE = re.compile(r'_(\d+)\.(?:png|jpg|jpeg|bmp|tiff)$', re.I)

    def __init__(self, root_dir, transform=None, recursive=False):
        self.root_dir = root_dir
        self.transform = transform
        self.files = []
        for dirpath, dirnames, filenames in os.walk(root_dir):
            for fn in filenames:
                if re.search(r'\.(png|jpg|jpeg|bmp|tiff)$', fn, re.I):
                    self.files.append(os.path.join(dirpath, fn))
            if not recursive:
                break
        if len(self.files) == 0:
            raise RuntimeError(f"No image files found in {root_dir}")
        self.samples = []
        for p in self.files:
            label = self._label_from_filename(p)
            if label is None:
                m = re.search(r'_(\d+)_', os.path.basename(p))
                if m:
                    label = int(m.group(1))
            if label is None:
                continue
            if not (0 <= label <= 99999):
                continue
            self.samples.append((p, label))
        if len(self.samples) == 0:
            raise RuntimeError(f"No labeled images found in {root_dir}")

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
        if len(s) > 5:
            s = s[-5:]
        arr = [10, 10, 10, 10, 10]
        for i, ch in enumerate(reversed(s)):
            arr[4 - i] = ord(ch) - ord('0')
        return arr

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
            img = transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])(img)
        target = torch.tensor(self.num_to_target_array(label), dtype=torch.long)
        return img, target

class SeparableConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))

class SmallNumberNet(nn.Module):
    def __init__(self, num_classes_per_pos=11, positions=5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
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
        self.heads = nn.ModuleList([nn.Linear(hidden, num_classes_per_pos) for _ in range(positions)])

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.avgpool(x)
        x = self.fc_shared(x)
        outs = [head(x) for head in self.heads]
        return torch.stack(outs, dim=1)

def decode_output(preds):
    with torch.no_grad():
        idx = preds.argmax(dim=2).cpu().numpy()
        out = []
        for row in idx:
            digits = [str(d) for d in row if d != 10]
            out.append(''.join(digits) if digits else "0")
        return out

def target_array_to_str(tensor):
    arr = tensor.cpu().numpy().tolist()
    digits = [str(d) for d in arr if d != 10]
    return ''.join(digits) if digits else "0"

def train_one_epoch(model, loader, optimizer, device, epoch):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Train {epoch}")
    for i, (imgs, targets) in pbar:
        imgs, targets = imgs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = sum(criterion(outputs[:, p, :], targets[:, p]) for p in range(outputs.size(1)))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{total_loss/(i+1):.4f}'})
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    correct_full = 0
    correct_per_pos = [0]*5
    with torch.no_grad():
        for imgs, targets in loader:
            imgs, targets = imgs.to(device), targets.to(device)
            outputs = model(imgs)
            loss = sum(criterion(outputs[:, p, :], targets[:, p]) for p in range(outputs.size(1)))
            total_loss += loss.item()
            preds = outputs.argmax(dim=2)
            total += imgs.size(0)
            for p in range(outputs.size(1)):
                correct_per_pos[p] += (preds[:, p] == targets[:, p]).sum().item()
            correct_full += (preds == targets).all(dim=1).sum().item()
    avg_loss = total_loss / len(loader)
    per_pos_acc = [c/total for c in correct_per_pos]
    return avg_loss, per_pos_acc, correct_full/total

def get_transforms(img_size=128):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
    ])

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=str, default="new_dataset")
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--img-size', type=int, default=128)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--save', type=str, default='num_model.pt')
    p.add_argument('--jit-save', type=str, default='num_model_jit.pt')
    p.add_argument('--test-split', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device('cpu')

    full_ds = NumberImageDataset(args.data_dir, transform=get_transforms(args.img_size))
    n = len(full_ds)
    n_val = max(1, int(n * args.test_split))
    n_train = n - n_val
    train_ds, val_ds = torch.utils.data.random_split(full_ds, [n_train, n_val])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = SmallNumberNet(num_classes_per_pos=11, positions=5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    for epoch in range(1, args.epochs+1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, train_loader, optimizer, device, epoch)
        val_loss, per_pos_acc, full_acc = evaluate(model, val_loader, device)
        scheduler.step()
        t1 = time.time()
        print(f"Epoch {epoch}: train_loss={tr_loss:.4f} val_loss={val_loss:.4f} "
              f"per_pos={[f'{a:.3f}' for a in per_pos_acc]} full_acc={full_acc:.3f} time={t1-t0:.1f}s")
        if full_acc > best_acc:
            best_acc = full_acc
            torch.save({'model_state_dict': model.state_dict(), 'args': vars(args)}, args.save)
            print(f"  -> saved best model (full_acc={best_acc:.3f}) to {args.save}")

    try:
        example = torch.zeros(1,3,args.img_size,args.img_size)
        traced = torch.jit.trace(model.eval(), example)
        traced.save(args.jit_save)
        print(f"JIT model saved to {args.jit_save}")
    except Exception as e:
        print("JIT export failed:", e)

    print("Training finished. Best full accuracy:", best_acc)

if __name__ == "__main__":
    main()
