import numpy as np
import requests
from PIL import Image
from io import BytesIO


def get_image_from_url(url: str, label: str) -> Image.Image:
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    image = Image.open(BytesIO(response.content)).convert("RGB")
    print(f"{label} loaded: {image.size[0]}x{image.size[1]} px")
    return image


def apply_salt_and_pepper(image: Image.Image, amount: float = 0.05) -> Image.Image:
    arr = np.array(image, dtype=np.uint8).copy()
    total_pixels = arr.shape[0] * arr.shape[1]
    num_noise = int(total_pixels * amount)

    # Salt (white pixels)
    salt_coords = [np.random.randint(0, dim, num_noise) for dim in arr.shape[:2]]
    arr[salt_coords[0], salt_coords[1]] = 255

    # Pepper (black pixels)
    pepper_coords = [np.random.randint(0, dim, num_noise) for dim in arr.shape[:2]]
    arr[pepper_coords[0], pepper_coords[1]] = 0

    return Image.fromarray(arr)


def apply_gaussian_noise(image: Image.Image, mean: float = 0, std: float = 25) -> Image.Image:
    arr = np.array(image, dtype=np.float32)
    noise = np.random.normal(mean, std, arr.shape)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def process_image(image: Image.Image, prefix: str):
    sp = apply_salt_and_pepper(image)
    gauss = apply_gaussian_noise(image)

    image.save(f"{prefix}_original.png")
    sp.save(f"{prefix}_salt_and_pepper.png")
    gauss.save(f"{prefix}_gaussian.png")

    print(f"  Saved: {prefix}_original.png")
    print(f"  Saved: {prefix}_salt_and_pepper.png")
    print(f"  Saved: {prefix}_gaussian.png")


def main():
    print("=== Salt & Pepper + Gaussian Noise ===\n")

    url1 = input("Enter URL for Image 1: ").strip()
    url2 = input("Enter URL for Image 2: ").strip()

    image1 = get_image_from_url(url1, "Image 1")
    image2 = get_image_from_url(url2, "Image 2")

    print("\n--- Processing Image 1 ---")
    process_image(image1, "image1")

    print("\n--- Processing Image 2 ---")
    process_image(image2, "image2")

    print("\nDone! 6 images saved.")


if __name__ == "__main__":
    main()
