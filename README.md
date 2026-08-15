# 🐲DADNet
This is the implementation of the image deraining network DADNet.

# Abstract

Single image deraining remains a challenging lowlevel vision task due to insufficient rain-background disentanglement, neglected directional rain properties, and inflexible cross-branch feature interaction. We propose a Direction-Aware Decoupled Network (DADNet) for single-image rain removal. The network adopts a multi-scale dual-branch parallel architecture to explicitly decouple background textures and rain streaks during feature learning. The core Dual-Stream Coupled Refinement Module (DCRM) performs asymmetric feature extraction: the rain branch combines Transformer blocks and directional strip attention to capture long-range context and oriented rain features, while the background branch adopts dynamic channelspatial attention to restore delicate texture details. The embedded Dynamic Coupled  epresentation Block (DCRB) leverages asymmetric gating and spatial-adaptive coupling to achieve flexible bidirectional feature exchange while preserving branch independence. Moreover, the Resolution Reconstruction Block
(RRB) introduces closed-loop physical decomposition constraints to regularize training and improve decomposition rationality. Experiments on four synthetic datasets validate the effectiveness and robustness of our decoupling and direction-aware modeling designs. 

## 🚀Model Section

Our deraining model is placed in the **Model** folder, and **DADNet.py** contains the implementation of this model.

## 👉Testing and Training Section

This section is located in the **Train&Test** folder, where **test.py** contains the testing code and **train.py** contains the training code.

### DataSets

[Baidu Disk](https://pan.baidu.com/s/1CszkwhFvJjWTapJdAOJXeg?pwd=2pfv)

Place both the `test` and `train` folders under the `DataSets` directory. Then you can run the **train.py**.

## Metrics and Parameters

The code for evaluating metrics is **PSNR&SSIM.py**, and the code for measuring parameter count and computational complexity is **Flops&Params.py**.
