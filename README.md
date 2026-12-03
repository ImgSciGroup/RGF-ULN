RGF_ULN

This repository is the PyTorch implementation of our paper *Robust Graph Feature Unsupervised Learning Network With Neighboring Awareness for Change Detection Using Multimodal Remote Sensing Images* (Zhiyong Lv, Yage Yang, Cheng Shi, Jie Zhang, Jun Gan, Wenming Zhou, Jón Atli Benediktsson), published in **Journal of Remote Sensing**.

## Requirements

- python==3.10
- pytorch (CUDA build, a single GPU is enough)
- numpy
- scipy
- scikit-image
- scikit-learn
- opencv-python
- imageio
- matplotlib
- pyyaml

### Prepare your data:

Please set up your folder like this:

```
rootdir\
data\dataset\
  |---- T1.png
  |---- T2.png
  |---- gt.png
```

`T1` / `T2` / `gt` are assembled from the `DATANAME` field of the matching block in `config.yaml`; set `SEGMENT` (the number of superpixels and the compactness) for your data as well. Create the `model_weight/` and `result/` folders before running.

## Contact us

If you have any problems when running the code, please do not hesitate to contact us or open an issue in this repository. Thanks.
