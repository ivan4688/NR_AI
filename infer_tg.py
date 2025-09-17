
import torch
import numpy as np
from PIL import Image
from typing import Union

from new_model_utils import SmallNumberNet

def load_model_for_inferencer(model_path: str, device: str = "cpu", model_type: str = "old"):

    device = torch.device(device)

    if model_type == "new":
        checkpoint = torch.load(model_path, map_location=device)
        if "model_state_dict" not in checkpoint:
            raise RuntimeError("В новой модели нет ключа model_state_dict!")
        model = SmallNumberNet(num_classes_per_pos=11, positions=5)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model

    try:
        model = torch.jit.load(model_path, map_location=device)
        model.eval()
        return model
    except Exception as e_js:
        obj = torch.load(model_path, map_location=device)
        if hasattr(obj, "eval") and callable(obj.eval):
            obj.eval()
            return obj
        raise RuntimeError(f"Не удалось загрузить модель {model_path}: {e_js}")

def _preprocess_pil(img: Image.Image, size=(128,128), grayscale: bool = False):
    if grayscale:
        img = img.convert("L")
        arr = np.asarray(img.resize(size)).astype(np.float32) / 255.0
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    else:
        img = img.convert("RGB")
        arr = np.asarray(img.resize(size)).astype(np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0)
    return t

def _decode_positional_output(out: torch.Tensor) -> str:
    preds = out.argmax(dim=2).cpu().numpy()[0]
    digits = [str(d) for d in preds if d != 10]
    return "".join(digits) if digits else "0"

def infer_imager(model, pil_img: Image.Image, model_type: str = "old", grayscale: bool = None) -> Union[int, str]:
    if model_type == "new":
        grayscale = False
    elif model_type == "old":
        grayscale = True if grayscale is None else grayscale

    device = next(model.parameters()).device
    x = _preprocess_pil(pil_img, size=(128,128), grayscale=grayscale).to(device)

    with torch.no_grad():
        out = model(x)

    if model_type == "new":
        return _decode_positional_output(out)

    if out.dim() == 2 and out.shape[1] > 100:
        return int(torch.argmax(out, dim=1).item())

    if out.dim() == 3:
        return _decode_positional_output(out)

    return str(out.cpu().numpy())
