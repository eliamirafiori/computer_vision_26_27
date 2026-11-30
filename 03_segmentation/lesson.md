# Image Segmentation

**Traditional Segmentation** involves partitioning an image into parts (Thresholding, Normalized Cuts, Graph Cuts, GrabCut, superpixels, etc.); however, the algorithm has no actual understanding of what these parts represent.

**Semantic Segmentation** algorithms attempt to:

1. Partition the image into meaningful parts

2. Associate every pixel in an input image with a class label (i.e., person, road, car, bus, etc.)

## Traditional Segmentation

In the first part of `main.py`, we apply **Otsu's Automatic Thresholding** using OpenCV. Instead of manually picking a cutoff intensity, Otsu's method analyzes the grayscale histogram and computes the optimal threshold $T$ that separates foreground from background:

$$
\text{mask}(x, y) = \begin{cases} 255 & \text{if } I(x, y) > T \\ 0 & \text{otherwise} \end{cases}
$$

### OpenCV Pipeline in `main.py`

1. **Preprocessing:** Convert the input image to grayscale (`cv2.cvtColor`) and smooth high-frequency sensor noise with a $5 \times 5$ Gaussian filter (`cv2.GaussianBlur`).

2. **Thresholding:** Run `cv2.threshold(..., cv2.THRESH_BINARY + cv2.THRESH_OTSU)` to obtain the optimal threshold $T$ and binary mask.

3. **Extraction:** Apply `cv2.bitwise_and` with the binary mask to isolate the foreground pixels.

**Limitation:** Traditional segmentation relies purely on low-level pixel intensities. If an object has multiple colors or uneven lighting, it gets split into disconnected regions—and the algorithm has no concept of *what* the segmented object is.

```shell
python main.py -i ./assets/test_image_01.jpg
```

## Semantic Segmentation

In the second part of `main.py`, we use pre-trained Deep Learning models from `torchvision.models.segmentation` to predict a dense, pixel-wise class map.

### Deep Learning Models

We use **DeepLabV3** with a **ResNet-50** backbone (`deeplabv3_resnet50`), alongside an optional lightweight alternative, **LR-ASPP** with a **MobileNetV3-Large** backbone (`lraspp_mobilenet_v3_large`), for faster inference.

* More on DeepLabV3: [Paper](https://arxiv.org/abs/1706.05587)

* More on LR-ASPP / MobileNetV3: [Paper](https://arxiv.org/abs/1905.02244)

Both models are pre-trained on COCO (Pascal VOC categories) and predict **20 object classes + 1 background**:

* Background (`__background__`)

* Aeroplane

* Bicycle

* Bird

* Boat

* Bottle

* Bus

* Car

* Cat

* Chair

* Cow

* Diningtable

* Dog

* Horse

* Motorbike

* Person

* Pottedplant

* Sheep

* Sofa

* Train

* Tvmonitor

### DL Pipeline in `main.py`

1. **Preprocessing (`weights.transforms()`):** Convert the OpenCV `BGR` image to `RGB`, permute dimensions from $(H, W, C)$ to $(C, H, W)$, and apply the model's built-in normalization and resizing.

2. **Forward Pass:** Pass the batch tensor through `model(batch)["out"]` inside `torch.no_grad()`, producing a score volume of shape $(1, 21, H_{\text{out}}, W_{\text{out}})$.

3. **Pixel-Wise Classification (`argmax`):** Take `argmax(dim=0)` across the $21$ class channels so every pixel is assigned the class ID with the highest probability (`classMap`).

4. **Visualization:** Map each class ID to an RGB color lookup table (`COLORS[classMap]`), resize back to the original image dimensions using `cv2.INTER_NEAREST`, and blend the colored mask with the input image.


```shell
python main.py -i ./assets/test_image_02.jpg
```

## Extending Classes with Fine-Tuning

Pre-trained models only recognize the $21$ classes they were trained on. If we pass a close-up flower photo, it will likely be misclassified as `pottedplant` or `__background__`. In the third part of `main.py`, we extend the lightweight **LR-ASPP MobileNetV3-Large** model from **$21$ to $22$ classes** by adding a new **`flower`** class (index `21`) without forgetting the original $21$ categories.

### 1. Weight Surgery on the Classifier Heads

In `LRASPP`, segmentation logits are produced by two $1 \times 1$ convolutional layers (`low_classifier` and `high_classifier`), where each output channel corresponds to one class:

* We **freeze** `student.backbone` (`requires_grad = False`) so shared visual feature extractors remain intact and training runs quickly.

* We replace both $1 \times 1$ convolutions with new layers having $22$ output channels, **copying the existing weights and biases** into channels $0 \dots 20$ so only channel $21$ (`flower`) starts from scratch.

### 2. Avoiding Catastrophic Forgetting (Teacher Pseudo-Labeling)

The **Oxford 102 Flowers** dataset provides binary masks (`1 = flower`, `0 = non-flower`), where background pixels might actually contain a `person`, `pottedplant`, or `dog`. Training directly with `0` for all non-flower pixels would erase the model's ability to recognize the original $21$ classes.

To prevent **catastrophic forgetting**, we use a **frozen 21-class teacher model**:

1. **Teacher Prediction:** Pass each training batch through the frozen pre-trained `teacher` model (`argmax(dim=1)`) to label non-flower pixels with their original COCO classes ($0 \dots 20$).

2. **Target Merging (`torch.where`):** Override pixels where the ground-truth flower mask equals $1$ with class index `21`, while keeping the teacher's labels everywhere else:

   $$
   y_{\text{merged}}(x, y) = \begin{cases} 21 & \text{if } \text{mask}_{\text{flower}}(x, y) = 1 \\ \hat{y}_{\text{teacher}}(x, y) & \text{otherwise} \end{cases}
   $$

3. **Pixel-Wise Loss:** Minimize `nn.CrossEntropyLoss()` between the student's $(B, 22, H, W)$ logits and $y_{\text{merged}}$, updating only the extended classifier heads with Adam.

### 3. Saving and Running Inference

Once fine-tuning completes, the updated weights are saved to `lraspp_22classes_flower.pth`, and we run inference on the input image with a new $22$-class legend (`EXTENDED_CLASSES`) to segment both everyday COCO objects and flowers simultaneously.

```shell
python main.py -e 10 -i ./assets/test_image_03.jpg
```
