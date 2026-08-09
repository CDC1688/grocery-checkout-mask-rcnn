# Simplifying Grocery Checkout with Deep Learning

**Instance segmentation for grocery self-checkout — recognising products at the pixel level so stores can drop the plastic barcode tags.**

[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](docs/paper.pdf)
[![Poster](https://img.shields.io/badge/poster-PDF-8b0000.svg)](docs/poster.pdf)
[![Python](https://img.shields.io/badge/python-3.x-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-ff6f00.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

Jing Ning, Yongfeng Li, Ajay Ramesh — Stanford University · CS 230: Deep Learning

[![Project poster](docs/poster.png)](docs/poster.pdf)

*Click the poster for the full-resolution PDF.*

---

## Results

A Mask R-CNN system that classifies and localises supermarket items at the pixel level,
tolerant to partial occlusion, at near-real-time speed.

| Metric | Result |
| --- | --- |
| Mean average precision (mAP), IoU 50:95 | **84%** |
| Mean average recall (mAR), IoU 50:90 | **81%** |
| Inference time | **~75 ms/image** |
| COCO-pretrained baseline, 10 epochs | 0.239 mAP |

Hyper-parameter tuning lifted the baseline by **28%**, all within a 10-epoch budget on a
single NVIDIA K80.

## Why this problem

Grocery stores stick plastic barcode tags onto loose produce so self-checkout can identify it.
That creates plastic waste, leaves glue residue on food, costs labour to apply, and the tags
tear off — which jams the checkout line anyway.

A model that recognises the item directly removes the tag entirely. The requirement is
harder than plain classification: the system has to handle **multiple instances of multiple
products in one frame**, so it needs instance segmentation rather than image-level labels or
bounding boxes alone.

## Dataset

[MVTec Densely Segmented Supermarket (D2S)][d2s] — a benchmark built to look like a real
checkout belt.

| Property | Value |
| --- | --- |
| Classes | 60 unique grocery products |
| Objects | 15,654 |
| Resolution | 1920 × 1440 RGB |
| Backgrounds | 6, with varied lighting and rotation |
| Annotations | MS-COCO format — boxes plus per-pixel masks |

We sampled 3,600 images split 80:10:10 into **2,880 train / 360 validation / 360 test**,
normalised to zero mean using training-set statistics, with a mini-batch size of 2 to fit the
single-GPU budget.

## Method

Mask R-CNN extends Faster R-CNN with a third output branch that predicts an object mask
alongside the class and bounding box, requiring much finer spatial layout than the other two.

1. **Backbone** — CNN feature extractor (ResNet-50 / ResNet-101), turning a 1024×1024×3 image
   into a 32×32×2048 feature map.
2. **Region Proposal Network** — scans feature maps rather than the image itself, with a
   Feature Pyramid Network supplying multi-scale features, and emits regions of interest.
3. **RoI classification and bounding box** — RoIAlign fixes the misalignment that RoIPool
   introduces, then softmax classification and box regression.
4. **Segmentation masks** — 28×28 float masks per positive RoI, scaled to the box at
   inference.

Trained with the standard multi-task RoI loss:

$$L = L_{cls} + L_{box} + L_{mask}$$

where $L_{mask}$ applies a per-pixel sigmoid and averages binary cross-entropy, defined only
on the ground-truth class's mask so classes don't compete.

## What the tuning found

Search order was optimiser → learning rate → architecture. Adam needed much lower learning
rates and stretched training time, so **SGD with momentum** was chosen on a `< 2s/step`
budget. Learning rate was searched on a log scale, narrowed to (0.001, 0.01), then random
searched — landing on **0.002** with weight decay 0.0001.

**Backbone** — depth helps, modestly:

| Backbone | AP<sub>50:95</sub> | AP<sub>50</sub> | AP<sub>75</sub> | AP<sub>M</sub> | AP<sub>L</sub> |
| --- | --- | --- | --- | --- | --- |
| ResNet-50 | 0.753 | 0.962 | 0.962 | 0.314 | 0.756 |
| **ResNet-101** | **0.788** | 0.957 | 0.924 | 0.291 | **0.791** |

**Image size** — the single biggest lever, and the clearest trade-off:

| Image size | AP<sub>50:95</sub> | AP<sub>50</sub> | AP<sub>75</sub> | AP<sub>M</sub> | AP<sub>L</sub> |
| --- | --- | --- | --- | --- | --- |
| **800×1024** | **0.837** | 0.979 | 0.979 | **0.61** | **0.839** |
| 512×512 | 0.753 | 0.962 | 0.962 | 0.314 | 0.756 |
| 256×256 | 0.04 | 0.072 | 0.042 | 0 | 0.058 |

At 256×256 the model collapses — small objects vanish. We ran with **512×512** to balance
accuracy against training time.

**Layers to re-train** — with a small labelled dataset, freezing early layers beats
fine-tuning everything:

| Layers tuned | AP<sub>50:95</sub> | AP<sub>50</sub> | AP<sub>75</sub> | AP<sub>M</sub> | AP<sub>L</sub> |
| --- | --- | --- | --- | --- | --- |
| Heads only | 0.625 | 0.946 | 0.764 | 0.147 | 0.628 |
| **3+** | **0.84** | **0.98** | **0.97** | 0.451 | **0.843** |
| 4+ | 0.795 | 0.976 | 0.958 | 0.441 | 0.798 |
| All | 0.753 | 0.962 | 0.962 | 0.314 | 0.756 |

Tuning from block 3 onward beat tuning everything by nearly 9 points of AP — the transfer
learning result that carried the project.

Inspecting intermediate feature maps showed activations concentrating on uniquely
identifying regions of each product, and predictions held up under partial occlusion,
varied backgrounds, and different lighting.

## Repository layout

```
mrcnn/              Mask R-CNN implementation — model, config, utils, visualisation
data_preprocess/    D2S and COCO preprocessing, AWS image download
d2s_example/        Notebooks — data inspection, weights, model, train/test split
images/             Architecture diagrams, annotation examples, qualitative results
docs/               Paper and poster
mvtectrain.py       Training entry point for the MVTec D2S dataset
MaskRCNN train.py   Mask R-CNN training script
d2s.ipynb           End-to-end walkthrough
```

## Running it

Multi-GPU note: for `gpu_count > 1`, `mrcnn/parallel_model.py` needs a `super().__init__()`
call at the top of `ParallelModel.__init__` before the existing body — otherwise Keras model
subclassing fails.

Training data is pulled from S3; see `data_preprocess/image_aws_download.py`. Configure the
AWS CLI with your access key, secret, region, and output format first, and create the local
target directory before downloading.

## Future work

Extending to adjacent tasks — fruit and vegetable sorting, quality control — and hardening
the model by increasing dataset complexity with images from more angles and backgrounds.

## Credits

Three-person team project for Stanford CS 230. Per the paper: *"Development was largely a
collaborative effort with all team members working together and equally on research, coding,
model parameter tuning and writing."*

Thanks to the CS 230 teaching staff, with special thanks to Zahra Koochak for help at every
step from proposal to final report.

The Mask R-CNN implementation is [Matterport's][matterport] Keras/TensorFlow reference
implementation. Originally developed at
[yongfeng-li/CS230_fall_2019_Fruit_Detection][origin]; this repository preserves the full
commit history.

## Citation

```bibtex
@techreport{ning2019grocery,
  title       = {Simplifying Grocery Checkout with Deep Learning},
  author      = {Ning, Jing and Li, Yongfeng and Ramesh, Ajay},
  institution = {Stanford University},
  type        = {CS 230 Final Report},
  year        = {2019}
}
```

## License

MIT — see [LICENSE](./LICENSE).

[d2s]: https://arxiv.org/abs/1804.08292
[matterport]: https://github.com/matterport/Mask_RCNN
[origin]: https://github.com/yongfeng-li/CS230_fall_2019_Fruit_Detection
