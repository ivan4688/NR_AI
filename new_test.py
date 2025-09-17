
import os
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torch
from tqdm import tqdm

try:
    from new_main import SmallNumberNet, get_transforms, decode_output
except Exception as e:
    raise ImportError("Не удалось импортировать SmallNumberNet/get_transforms/decode_output "
                      "из main_5digit_rgb.py") from e

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")

def smart_load_model(model_path, device='cpu', positions=5):
    device = torch.device(device)
    try:
        m = torch.jit.load(model_path, map_location=device)
        m.eval()
        print(f"[+] Loaded TorchScript model via torch.jit.load('{model_path}')")
        return m, True
    except Exception as e:
        print(f"[-] torch.jit.load failed, пробуем torch.load: {e}")

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model = SmallNumberNet(num_classes_per_pos=11, positions=positions).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"[+] Loaded state-dict checkpoint from '{model_path}'")
    return model, False

def annotate_image(img: Image.Image, text: str, color="red"):
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", size=18)
    except:
        font = ImageFont.load_default()
    draw.text((5, 5), text, fill=color, font=font)
    return img

def batch_infer_folder(model_path, images_dir, out_csv=None,
                       img_size=128, batch_size=64, device='cpu',
                       verbose=True, show=False, save_vis=None,
                       positions=5):
    model, _ = smart_load_model(model_path, device=device, positions=positions)
    transform = get_transforms(img_size=img_size)

    files = [f for f in sorted(os.listdir(images_dir)) if f.lower().endswith(IMAGE_EXTS)]
    if len(files) == 0:
        print("Нет изображений в папке.")
        return []

    results = []
    batch_imgs, batch_names, pil_cache = [], [], []

    def flush_batch():
        nonlocal batch_imgs, batch_names, pil_cache, results
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs, dim=0).to(device)
        with torch.no_grad():
            out = model(x)
        preds = decode_output(out)
        for name, p, orig in zip(batch_names, preds, pil_cache):
            results.append((name, p))
            if verbose:
                print(f"{name}: {p}")
            if show or save_vis:
                annotated = annotate_image(orig.copy(), f"Pred: {p}", color="red")
                if show:
                    annotated.show()
                if save_vis:
                    os.makedirs(save_vis, exist_ok=True)
                    annotated.save(os.path.join(save_vis, name))
        batch_imgs, batch_names, pil_cache = [], [], []

    for fname in tqdm(files, desc="Files"):
        path = os.path.join(images_dir, fname)
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"Skipping {fname}: {e}")
            continue
        tensor = transform(img)
        batch_imgs.append(tensor)
        batch_names.append(fname)
        pil_cache.append(img)
        if len(batch_imgs) >= batch_size:
            flush_batch()
    flush_batch()

    if out_csv:
        with open(out_csv, "w", newline='', encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "prediction"])
            writer.writerows(results)
        print(f"[+] Saved {len(results)} predictions to {out_csv}")

    return results

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="путь к модели .pt/.pth")
    p.add_argument("--images", required=True, help="папка с изображениями")
    p.add_argument("--out", help="CSV файл для результатов")
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--show", action="store_true", help="показать изображения с предсказаниями")
    p.add_argument("--save-vis", help="сохранять визуализацию в папку")
    args = p.parse_args()
    batch_infer_folder(args.model, args.images, out_csv=args.out,
                       img_size=args.img_size, batch_size=args.batch_size,
                       device=args.device, verbose=True,
                       show=args.show, save_vis=args.save_vis,
                       positions=5)