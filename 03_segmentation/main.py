import argparse
import os
import tarfile
import time
import urllib.request

import cv2
import imutils
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    LRASPP_MobileNet_V3_Large_Weights,
    deeplabv3_resnet50,
    lraspp_mobilenet_v3_large,
)

# Parse Arguments

ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True, help="path to input image")
ap.add_argument("-w", "--width", type=int, default=500, help="display width in pixels")
ap.add_argument(
    "-e", "--epochs", type=int, default=3, help="fine-tuning epochs for new class"
)
args = vars(ap.parse_args())


# TRADITIONAL SEGMENTATION (Otsu's Thresholding)

image = cv2.imread(args["image"])
if image is None:
    raise FileNotFoundError(f"Could not load image: {args['image']}")
image = imutils.resize(image, width=args["width"])

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

threshold_value, mask = cv2.threshold(
    blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)
print(f"Optimal Otsu threshold: {threshold_value}")

segmented = cv2.bitwise_and(image, image, mask=mask)

# Display Otsu results with Matplotlib
fig1, axes1 = plt.subplots(1, 3, figsize=(14, 4.5))
axes1[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
axes1[0].set_title("1. Input Image")
axes1[1].imshow(mask, cmap="gray")
axes1[1].set_title(f"2. Otsu Mask (T={threshold_value:.0f})")
axes1[2].imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
axes1[2].set_title("3. Segmented Object")
for ax in axes1:
    ax.axis("off")
plt.tight_layout()
plt.show()


# DEEP LEARNING SEMANTIC SEGMENTATION (Pre-trained 21 Classes)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Loading pre-trained model on {device}...")

weights = DeepLabV3_ResNet50_Weights.DEFAULT
model = deeplabv3_resnet50(weights=weights).to(device).eval()

# Alternative lighter pre-trained model:
# weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
# model = lraspp_mobilenet_v3_large(weights=weights).to(device).eval()

preprocess = weights.transforms()
CLASSES = weights.meta["categories"]  # 21 classes ('__background__' + 20 objects)
for cls in CLASSES:
    print(f"- {cls.capitalize()}")

# Create class colors & legend
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(CLASSES) - 1, 3), dtype="uint8")
COLORS = np.vstack([[0, 0, 0], COLORS]).astype("uint8")  # Black for __background__

legend = np.zeros(((len(CLASSES) * 25) + 25, 300, 3), dtype="uint8")
for i, (className, color) in enumerate(zip(CLASSES, COLORS)):
    bgr = [int(c) for c in color]
    cv2.putText(
        legend,
        className,
        (5, (i * 25) + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        2,
    )
    cv2.rectangle(legend, (100, (i * 25)), (300, (i * 25) + 25), tuple(bgr), -1)

# Convert BGR (OpenCV) -> RGB (PyTorch) and arrange as (C, H, W) tensor
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
input_tensor = torch.from_numpy(image_rgb).permute(2, 0, 1)
batch = preprocess(input_tensor).unsqueeze(0).to(device)

# Run inference
start = time.time()
with torch.no_grad():
    output = model(batch)["out"]  # Shape: (1, 21, H_out, W_out)
print(f"[INFO] Pre-trained inference took {time.time() - start:.4f} seconds")

# Build colored mask and blend with original image
classMap = output[0].argmax(dim=0).cpu().numpy()
sem_mask = COLORS[classMap]
sem_mask = cv2.resize(
    sem_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
)
blended = ((0.2 * image) + (0.8 * sem_mask)).astype("uint8")

# Display 21-class results with Matplotlib
fig2, axes2 = plt.subplots(
    1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [1.1, 2, 2]}
)
axes2[0].imshow(cv2.cvtColor(legend, cv2.COLOR_BGR2RGB))
axes2[0].set_title("Legend (21 Classes)")
axes2[1].imshow(image_rgb)
axes2[1].set_title("Input")
axes2[2].imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
axes2[2].set_title("Semantic Segmentation (21 Classes)")
for ax in axes2:
    ax.axis("off")
plt.tight_layout()
plt.show()


# EXTENDING CLASSES WITH FINE-TUNING (21 -> 22 Classes: Adding "Flower")

print("\n[INFO] Preparing class-incremental fine-tuning (+ 'flower' class)...")

# Frozen 21-class teacher prevents catastrophic forgetting of original classes
teacher_weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
teacher = lraspp_mobilenet_v3_large(weights=teacher_weights).to(device).eval()

# Load a second LRASPP model and extend its heads from 21 to 22 classes
student = lraspp_mobilenet_v3_large(weights=teacher_weights)
EXTENDED_CLASSES = list(teacher_weights.meta["categories"]) + ["flower"]
num_old = len(EXTENDED_CLASSES) - 1  # 21
num_new = len(EXTENDED_CLASSES)  # 22

# Freeze MobileNetV3 backbone so existing visual features stay intact
for param in student.backbone.parameters():
    param.requires_grad = False

# Replace both 1x1 classifier convolutions while copying weights for classes 0..20
for attr_name in ("low_classifier", "high_classifier"):
    old_conv = getattr(student.classifier, attr_name)
    new_conv = nn.Conv2d(old_conv.in_channels, num_new, kernel_size=1)
    with torch.no_grad():
        new_conv.weight[:num_old].copy_(old_conv.weight)
        new_conv.bias[:num_old].copy_(old_conv.bias)
    setattr(student.classifier, attr_name, new_conv)

student = student.to(device)


# Download Oxford 102 Flowers images and official pixel segmentation masks
flower_ds = datasets.Flowers102(root="./data", split="train", download=True)
seg_dir = os.path.join("./data", "flowers-102", "segmim")
if not os.path.exists(seg_dir):
    tgz_path = os.path.join("./data", "flowers-102", "102segmentations.tgz")
    seg_url = "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102segmentations.tgz"
    print("[INFO] Downloading Oxford 102 Flowers segmentation masks...")
    urllib.request.urlretrieve(seg_url, tgz_path)
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=os.path.join("./data", "flowers-102"))
    os.remove(tgz_path)

# Use a compact subset of 160 flower images for fast fine-tuning
train_files = flower_ds._image_files # [:160]
img_size = (256, 256)
batch_size = 8

normalize = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, student.parameters()), lr=1e-5
)
criterion = nn.CrossEntropyLoss()

print("\n[INFO] Fine-Tuning our network...")


for epoch in range(1, args["epochs"] + 1):
    student.train()
    running_loss = 0.0
    num_batches = 0

    # Shuffle indices each epoch
    perm = torch.randperm(len(train_files)).tolist()

    for start_idx in range(0, len(train_files), batch_size):
        batch_indices = perm[start_idx : start_idx + batch_size]
        batch_imgs = []
        batch_masks = []

        for idx in batch_indices:
            img_path = train_files[idx]
            mask_path = os.path.join(
                seg_dir, img_path.name.replace("image_", "segmim_")
            )

            # Load and resize RGB image
            fl_bgr = cv2.imread(str(img_path))
            fl_rgb = cv2.cvtColor(fl_bgr, cv2.COLOR_BGR2RGB)
            fl_rgb = cv2.resize(fl_rgb, img_size, interpolation=cv2.INTER_LINEAR)
            batch_imgs.append(normalize(fl_rgb))

            # Load mask (nearest-neighbor preserves discrete pixel labels)
            m_bgr = cv2.imread(mask_path)
            m_bgr = cv2.resize(m_bgr, img_size, interpolation=cv2.INTER_NEAREST)

            # Background is blue (high B, low G, low R); flower pixels become 1
            is_bg = (
                (m_bgr[:, :, 0] > 200) & (m_bgr[:, :, 1] < 30) & (m_bgr[:, :, 2] < 30)
            )
            binary_mask = (~is_bg).astype(np.int64)
            batch_masks.append(torch.from_numpy(binary_mask))

        images_batch = torch.stack(batch_imgs).to(device)
        flower_masks = torch.stack(batch_masks).to(device)

        # Teacher labels non-flower pixels using the 21 original classes
        with torch.no_grad():
            teacher_labels = teacher(images_batch)["out"].argmax(dim=1)

        # Assign class 21 where ground-truth is flower, keep teacher labels elsewhere
        merged_targets = torch.where(flower_masks == 1, 21, teacher_labels)

        optimizer.zero_grad()
        logits = student(images_batch)["out"]  # Shape: (B, 22, 256, 256)
        loss = criterion(logits, merged_targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    print(
        f"Epoch [{epoch}/{args['epochs']}] "
        f"Fine-Tuning Loss: {running_loss / num_batches:.4f}"
    )

torch.save(student.state_dict(), "lraspp_22classes_flower.pth")
print("[INFO] Saved extended 22-class model to lraspp_22classes_flower.pth")

# Build extended 22-class legend & run inference on the input image
np.random.seed(42)
EXT_COLORS = np.random.randint(
    0, 255, size=(len(EXTENDED_CLASSES) - 1, 3), dtype="uint8"
)
EXT_COLORS = np.vstack([[0, 0, 0], EXT_COLORS]).astype("uint8")

ext_legend = np.zeros(((len(EXTENDED_CLASSES) * 25) + 25, 300, 3), dtype="uint8")
for i, (className, color) in enumerate(zip(EXTENDED_CLASSES, EXT_COLORS)):
    bgr = [int(c) for c in color]
    cv2.putText(
        ext_legend,
        className,
        (5, (i * 25) + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        2,
    )
    cv2.rectangle(ext_legend, (100, (i * 25)), (300, (i * 25) + 25), tuple(bgr), -1)

student.eval()
student_preprocess = teacher_weights.transforms()
student_batch = student_preprocess(input_tensor).unsqueeze(0).to(device)

with torch.no_grad():
    ext_output = student(student_batch)["out"]  # Shape: (1, 22, H_out, W_out)

ext_classMap = ext_output[0].argmax(dim=0).cpu().numpy()
ext_mask = EXT_COLORS[ext_classMap]
ext_mask = cv2.resize(
    ext_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
)
ext_blended = ((0.2 * image) + (0.8 * ext_mask)).astype("uint8")

# Display 22-class extended segmentation results with Matplotlib
fig3, axes3 = plt.subplots(
    1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.1, 2, 2]}
)
axes3[0].imshow(cv2.cvtColor(ext_legend, cv2.COLOR_BGR2RGB))
axes3[0].set_title("Legend (22 Classes)")
axes3[1].imshow(image_rgb)
axes3[1].set_title("Input")
axes3[2].imshow(cv2.cvtColor(ext_blended, cv2.COLOR_BGR2RGB))
axes3[2].set_title("Extended Segmentation (+ Flower)")
for ax in axes3:
    ax.axis("off")
plt.tight_layout()
plt.show()
