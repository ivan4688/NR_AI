import os
import cv2
import numpy as np
import random
import argparse

def generate_images(n_images=1, size=128, num_min=0, num_max=100, out_dir="tg"):
    os.makedirs(out_dir, exist_ok=True)
    for i in range(n_images):
        bg_color = random.choice([0, 255])
        img = np.full((size, size), bg_color, dtype=np.uint8)

        number = random.randint(num_min, num_max)
        text = str(number)

        font = cv2.FONT_HERSHEY_SIMPLEX

        font_scale = random.uniform(0.5, 2.5)
        thickness = random.randint(1, 3)

        while True:
            (w, h), _ = cv2.getTextSize(text, font, font_scale, thickness)
            if w < size * 0.9 and h < size * 0.9:
                break
            font_scale *= 0.9

        x = (size - w) // 2
        y = (size + h) // 2

        text_color = 255 - bg_color
        cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness)
        filename = os.path.join(out_dir, f"image{i}.png")
        cv2.imwrite(filename, img)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_images", type=int, default=100)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--num_min", type=int, default=0)
    parser.add_argument("--num_max", type=int, default=9999)
    parser.add_argument("--out_dir", type=str, default="test")
    args = parser.parse_args()
