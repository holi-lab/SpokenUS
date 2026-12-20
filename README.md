# [EMNLP 2026] SpokenUS

[![arXiv](https://img.shields.io/badge/arXiv-2603.16783-b31b1b.svg?logo=arxiv&logoColor=red)](https://arxiv.org/abs/2603.16783)
[![Project Page](https://img.shields.io/badge/Project-Page-4C8BF5.svg)](https://holi-lab.github.io/SpokenUS/)
[![SpokenUS](https://img.shields.io/badge/Code-SpokenUS-181717.svg?logo=github)](https://github.com/holi-lab/SpokenUS/tree/main/SpokenUS)
[![SpokenTOD](https://img.shields.io/badge/Code-SpokenTOD-181717.svg?logo=github)](https://github.com/holi-lab/SpokenUS/tree/main/SpokenTOD)
[![Dataset](https://img.shields.io/badge/Hugging_Face-SpokenTOD-FFD21E.svg)](https://huggingface.co/datasets/holi-lab/SpokenTOD)

We introduce **SpokenTOD**, a spoken TOD dataset comprising 52,390 dialogues and 1,034 hours of speech, augmented with four spoken user behaviors—cross-turn slots, barge-in, disfluency, and emotional prosody. Explore the augmentation and synthesis pipeline in the [`SpokenTOD/`](SpokenTOD/) directory, and download the published dataset from [Hugging Face](https://huggingface.co/datasets/holi-lab/SpokenTOD).

Building on SpokenTOD, we present **SpokenUS**, a spoken user simulator grounded in TOD with a dedicated architecture for barge-in.

## Repository Structure

- [`SpokenTOD/`](SpokenTOD/) contains the complete SpokenTOD data construction, augmentation, normalization, and speech synthesis code, together with its tests and release manifests.
- [`SpokenUS/`](SpokenUS/) contains the SpokenUS training and inference code.

## Citation

```bibtex
@inproceedings{lee-etal-2026-spokenus,
    title = "{S}poken{US}: A Spoken User Simulator for Task-Oriented Dialogue",
    author = "Lee, Jonggeun  and
      Pyo, Junseong  and
      Park, Jeongmin  and
      Jo, Yohan",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.87/",
    doi = "10.18653/2026.emnlp-main.87",
    pages = "2035--2070",
    ISBN = "979-8-89176-459-0"
}
```

------

## License

SpokenTOD contains data derived from multiple source datasets, and each source-specific license governs its derived portion. The included [`SpokenTOD/samples/SpokenWOZ.json`](SpokenTOD/samples/SpokenWOZ.json) example is derived from [SpokenWOZ](https://spokenwoz.github.io/) and is therefore distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [SpokenTOD dataset card](https://huggingface.co/datasets/holi-lab/SpokenTOD) for the complete licensing and attribution requirements.
