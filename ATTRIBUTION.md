# Data and model attribution

- PlantVillage color dataset: https://huggingface.co/datasets/mohanty/PlantVillage and https://github.com/spMohanty/PlantVillage-Dataset.
- MobileNetV2 initialization: https://huggingface.co/google/mobilenet_v2_1.0_224; the 38-class disease checkpoint is a fine-tuned adaptation. Check upstream terms before any public weight distribution.
- Sandler et al., MobileNetV2: Inverted Residuals and Linear Bottlenecks, CVPR 2018, https://arxiv.org/abs/1801.04381.
- Open Images V7 (human-verified image-level labels): https://storage.googleapis.com/openimages/web/download_v7.html; images acquired from the CVDF Open Images public dataset bucket. Raw images remain local; IDs retained for attribution and reproducibility.
- Synthetic invalid inputs created procedurally for the gate evaluation (not additional real-world photo evidence).
