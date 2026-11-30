# Semantic Segmentation

__Traditional Segmentation__ involves partitioning an image into parts (Normalized Cuts, Graph Cuts, Grab Cuts, superpixels, etc.); however, the algorithm has no actual understanding of what these parts represent.

__Semantic Segmentation__ algorithms attempt to:

1. Partition the image into meaningful parts
2. Associate every pixel in an input image with a class label (i.e., person, road, car, bus, etc.)

## Deep Learning Method

[ENet Architecture](./assets/opencv_semantic_segmentation_arch.jpg)

More on ENet: [Paper](https://arxiv.org/abs/1606.02147).

The model size itself is only 3.2MB, that's pretty awesome. It's trained on 19 classes + 1 unlabeled:

- Unlabeled (i.e., background)
- Road
- Sidewalk
- Building
- Wall
- Fence
- Pole
- TrafficLight
- TrafficSign
- Vegetation
- Terrain
- Sky
- Person
- Rider
- Car
- Truck
- Bus
- Train
- Motorcycle
- Bicycle

We are going to apply __Semantic Segmentation__ to extract a dense, pixel-wise map of each of these classes in images.
