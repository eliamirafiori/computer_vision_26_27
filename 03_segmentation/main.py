import numpy as np
import argparse
import imutils
import time
import cv2

# PARSING USER INPUT

ap = argparse.ArgumentParser()
ap.add_argument("-i", "--image", required=True, help="path to input image")
ap.add_argument(
    "-w",
    "--width",
    type=int,
    default=500,
    help="desired width (in pixels) of input image",
)
args = vars(ap.parse_args())

# CREATING CLASS COLORS

# Load the class label names
CLASSES = open("./assets/cityscapes_classes.txt").read().strip().split("\n")

# Initialize a list of colors to represent each class label in the mask
# (starting with 'black' for the background/unlabeled regions)
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(CLASSES) - 1, 3), dtype="uint8")
COLORS = np.vstack([[0, 0, 0], COLORS]).astype("uint8")

# CREATING CLASS-COLOR LEGEND

# Initialize the legend visualization
legend = np.zeros(((len(CLASSES) * 25) + 25, 300, 3), dtype="uint8")
# Loop over the class names + colors
for i, (className, color) in enumerate(zip(CLASSES, COLORS)):
    # Draw the class name + color on the legend
    color = [int(c) for c in color]
    cv2.putText(
        legend,
        className,
        (5, (i * 25) + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        2,
    )
    cv2.rectangle(legend, (100, (i * 25)), (300, (i * 25) + 25), tuple(color), -1)

# LOADING MODEL FROM DISK

# Load our serialized model from disk
print("[INFO] loading model...")
net = cv2.dnn.readNet(
    "./assets/cityscapes_weights.caffemodel", "./assets/enet_deploy_final.prototxt"
)
# Load the input image, resize it, and construct a blob from it,
# but keeping in mind that the original
# input image dimensions ENet was trained on was 1024x512
image = cv2.imread(args["image"])
image = imutils.resize(image, width=args["width"])
blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (1024, 512), 0, swapRB=True, crop=False)

# ANALIZE THE INPUT IMAGE

# Perform a forward pass using the segmentation model
net.setInput(blob)
start = time.time()
output = net.forward()
end = time.time()
# Show the amount of time inference took
print("[INFO] inference took {:.4f} seconds".format(end - start))

# CHECK THE RESULTING MASK

# Infer the total number of classes along with the spatial dimensions
# of the mask image via the shape of the output array
numClasses, height, width = output.shape[1:4]
# Our output class ID map will be num_classes x height x width in size,
# so we take the argmax to find the class label with the largest probability
# for each and every (x, y)-coordinate in the image
classMap = np.argmax(output[0], axis=0)
# Given the class ID map, we can map each of the class IDs to its corresponding color
mask = COLORS[classMap]

# VISUALIZE THE RESULTING MASK

# Resize the mask and class map such that its dimensions match the
# original size of the input image (we're not using the class map
# here for anything else but this is how you would resize it just in
# case you wanted to extract specific pixels/classes)
mask = cv2.resize(
    mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
)
classMap = cv2.resize(
    classMap, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
)
# Perform a weighted combination of the input image with the mask to
# form an output visualization
output = ((0.4 * image) + (0.6 * mask)).astype("uint8")
# Show the input and output images
cv2.imshow("Legend", legend)
cv2.imshow("Input", image)
cv2.imshow("Output", output)
cv2.waitKey(0)
