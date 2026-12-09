# 🌌 DreamX-Phi

**DreamX-Phi 1.0: Action-Conditioned Video World Model for Robotic Manipulation**

DreamX-Phi is a geometry-aware video world model built on Wan2.2-TI2V-5B.
Given an initial observation and a prescribed robot action sequence, it predicts
future video with multi-arm PRoPE conditioning and an encoded-flow stream.

[Paper](https://arxiv.org/abs/2608.13489) · [Inference guide](INFERENCE.md)

## Inference

The inference code reads model weights and inputs from local files and supports
single-device or eight-device execution on one machine. Weights and real example
media are not bundled in this repository.

See [INFERENCE.md](INFERENCE.md) for environment setup, model layout, input format,
and generation commands. Its examples use `$HOME/DreamX-Phi-assets` as the local
asset root.

## Citation

If you find this work useful, please cite:

```bibtex
@article{team2026dreamx,
  title   = {DreamX-Phi 1.0: Action-Conditioned Video World Model for Robotic Manipulation},
  author  = {Team, DreamX and Chen, Rui and Chu, Xiangxiang and Li, Geng and Li, Jifan and Shi, Qingfeng and Tang, Datao and Tang, Jing and Wang, Jun and Zhang, Pengfei},
  journal = {arXiv preprint arXiv:2608.13489},
  year    = {2026}
}
```

## License

See [LICENSE](LICENSE).
