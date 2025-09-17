import os
import cv2
import numpy as np
import random
import argparse

def random_color():
    return tuple(random.randint(0, 255) for _ in range(3))

def generate_images_(n_images=1, size=128, num_min=0, num_max=100, out_dir="tg"):
    os.makedirs(out_dir, exist_ok=True)

    fonts = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_PLAIN,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
        cv2.FONT_HERSHEY_COMPLEX_SMALL,
        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
        cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
    ]

    for i in range(n_images):
        bg_color = random_color()
        img = np.full((size, size, 3), bg_color, dtype=np.uint8)

        number = random.randint(num_min, num_max)
        text = str(number)

        font = random.choice(fonts)
        font_scale = random.uniform(1, 2.5)
        thickness = random.randint(1, 3)

        while True:
            text_color = random_color()
            if text_color != bg_color:
                break

        (w, h), _ = cv2.getTextSize(text, font, font_scale, thickness)

        while w >= size * 0.9 or h >= size * 0.9:
            font_scale *= 0.9
            (w, h), _ = cv2.getTextSize(text, font, font_scale, thickness)

        x = (size - w) // 2
        y = (size + h) // 2

        text_layer = np.zeros((size, size, 4), dtype=np.uint8)

        cv2.putText(
            text_layer, text, (x, y), font, font_scale,
            (255, 255, 255, 255), thickness, cv2.LINE_AA
        )

        angle = random.uniform(-20, 20)
        M = cv2.getRotationMatrix2D((size // 2, size // 2), angle, 1.0)
        rotated = cv2.warpAffine(
            text_layer,
            M,
            (size, size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0)
        )

        alpha = rotated[:, :, 3] / 255.0
        text_rgb = np.zeros((size, size, 3), dtype=np.uint8)
        text_rgb[:, :] = text_color

        for c in range(3):
            img[:, :, c] = (1 - alpha) * img[:, :, c] + alpha * text_rgb[:, :, c]

        # сохраняем
        filename = os.path.join(out_dir, f"image{i}_{number}.png")
        cv2.imwrite(filename, img)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_images", type=int, default=250)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--num_min", type=int, default=0)
    parser.add_argument("--num_max", type=int, default=99999)
    parser.add_argument("--out_dir", type=str, default="test")
    args = parser.parse_args()

    generate_images_(args.n_images, args.size, args.num_min, args.num_max, args.out_dir)

