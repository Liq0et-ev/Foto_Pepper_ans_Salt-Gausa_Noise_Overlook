import numpy as np
import requests
from PIL import Image
from io import BytesIO
from scipy.ndimage import uniform_filter, median_filter, gaussian_filter
import matplotlib.pyplot as plt


def load_image(url, label):
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    image = Image.open(BytesIO(response.content)).convert("RGB")
    print(f"{label} loaded — {image.size[0]}x{image.size[1]} px")
    return image


def salt_and_pepper(image, amount=0.05):
    arr = np.array(image, dtype=np.uint8).copy()
    h, w = arr.shape[:2]
    n = int(h * w * amount)
    r, c = np.random.randint(0, h, n), np.random.randint(0, w, n)
    arr[r, c] = 255
    r, c = np.random.randint(0, h, n), np.random.randint(0, w, n)
    arr[r, c] = 0
    return Image.fromarray(arr)


def gaussian_noise(image, mean=0, std=25):
    arr = np.array(image, dtype=np.float32)
    noise = np.random.normal(mean, std, arr.shape)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def apply_mean_filter(image, size=3):
    arr = np.array(image, dtype=np.float32)
    filtered = np.stack(
        [uniform_filter(arr[:, :, c], size=size) for c in range(3)], axis=2
    ).astype(np.uint8)
    return Image.fromarray(filtered)


def apply_median_filter(image, size=3):
    arr = np.array(image, dtype=np.uint8)
    filtered = np.stack(
        [median_filter(arr[:, :, c], size=size) for c in range(3)], axis=2
    )
    return Image.fromarray(filtered)


def apply_gaussian_filter(image, sigma=1.5):
    arr = np.array(image, dtype=np.float32)
    filtered = np.stack(
        [gaussian_filter(arr[:, :, c], sigma=sigma) for c in range(3)], axis=2
    ).astype(np.uint8)
    return Image.fromarray(filtered)


def main():
    url1 = input("Enter URL for Image 1: ").strip()
    url2 = input("Enter URL for Image 2: ").strip()

    img1 = load_image(url1, "Image 1")
    img2 = load_image(url2, "Image 2")

    noisy_images = {
        "img1_salt_and_pepper": salt_and_pepper(img1),
        "img1_gaussian":        gaussian_noise(img1),
        "img2_salt_and_pepper": salt_and_pepper(img2),
        "img2_gaussian":        gaussian_noise(img2),
    }

    filter_funcs = {
        "mean":     apply_mean_filter,
        "median":   apply_median_filter,
        "gaussian": apply_gaussian_filter,
    }

    results = {}
    for noisy_key, noisy_img in noisy_images.items():
        results[noisy_key] = {}
        for filter_name, fn in filter_funcs.items():
            results[noisy_key][filter_name] = fn(noisy_img)
            print(f"  Applied {filter_name:8s} filter to {noisy_key}")

    filter_labels = ["Mean Filter", "Median Filter", "Gaussian Filter"]

    for noisy_key, filtered_dict in results.items():
        noisy_img = noisy_images[noisy_key]
        filtered_imgs = list(filtered_dict.values())

        fig, axes = plt.subplots(1, 4, figsize=(18, 5))
        fig.suptitle(f"Source: {noisy_key.replace('_', ' ').title()}", fontsize=13, fontweight="bold")

        axes[0].imshow(noisy_img)
        axes[0].set_title("Noisy (input)", fontsize=10)
        axes[0].axis("off")

        for ax, fimg, label in zip(axes[1:], filtered_imgs, filter_labels):
            ax.imshow(fimg)
            ax.set_title(label, fontsize=10)
            ax.axis("off")

        plt.tight_layout()
        plt.savefig(f"{noisy_key}_filters.png", dpi=150, bbox_inches="tight")
        plt.show()
        print(f"Saved: {noisy_key}_filters.png")

    for noisy_key, filtered_dict in results.items():
        for filter_name, fimg in filtered_dict.items():
            fname = f"{noisy_key}_{filter_name}_filter.png"
            fimg.save(fname)
            print(f"Saved: {fname}")

    noisy_keys = list(results.keys())
    filter_names = list(filter_funcs.keys())

    fig, axes = plt.subplots(4, 3, figsize=(15, 20))
    fig.suptitle("All 12 Filtered Images", fontsize=16, fontweight="bold")

    for row, noisy_key in enumerate(noisy_keys):
        for col, filter_name in enumerate(filter_names):
            ax = axes[row][col]
            ax.imshow(results[noisy_key][filter_name])
            row_label = noisy_key.replace("_", " ").title()
            ax.set_title(f"{row_label}\n{filter_name.capitalize()} Filter", fontsize=8)
            ax.axis("off")

    plt.tight_layout()
    plt.savefig("all_12_filtered.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Full grid saved as all_12_filtered.png")


if __name__ == "__main__":
    main()
