# PyPotteryInk

<div align="center">

<img src="imgs/LogoInk.png" width="250"/>

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Open Source](https://img.shields.io/badge/Open%20Source-community--driven-green.svg)](https://lrncrd.github.io/PyPottery/community.html)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)](https://github.com/lrncrd/PyPotteryInk)
[![GPU Support](https://img.shields.io/badge/GPU-CUDA%20%7C%20MPS-green.svg)](https://github.com/lrncrd/PyPotteryInk)
[![HuggingFace](https://img.shields.io/badge/🤗%20Models-PyPotteryInk-yellow.svg)](https://huggingface.co/lrncrd/PyPotteryInk)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.culher.2025.06.016-blue.svg)](https://doi.org/10.1016/j.culher.2025.06.016)

*Transform archaeological pottery drawings into publication-ready illustrations with AI*

🚀 Try the [demo](https://githubtocolab.com/lrncrd/PyPotteryInk/blob/main/PyPotteryInk_example.ipynb) on Google Colab 🚀

</div>

---

## Introduction

As part of the **PyPottery** toolkit, **PyPotteryInk** is a deep learning application for automating the digital inking process of archaeological pottery drawings. It transforms pencil drawings into publication-ready illustrations while preserving the original characteristics and enhancing their analytical power.

<div align="center">
<img src="imgs/comparison.jpg" width="800"/>
<p><em>From pencil sketch to publication-ready illustration</em></p>
</div>

## ✨ Features

- **Single-Step Translation**: Convert pencil drawings to inked versions using state-of-the-art diffusion models
- **High-Resolution Processing**: Patch-based system for handling large drawings
- **Stippling Control**: Fine-grained control over dot patterns and shading
- **Batch Processing**: Efficient handling of multiple drawings with real-time progress
- **Multi-GPU Support**: CUDA (NVIDIA), MPS (Apple Silicon) and CPU fallback
- **Web Interface**: Local Flask interface with hardware check, model management, diagnostics and preprocessing statistics
- **Custom Models**: Upload and use your own fine-tuned models
- **Cloud Inking (beta)**: Optional second workflow that inks drawings with a general-purpose image model through OpenRouter, with no GPU needed (see below)

<div align="center">
<img src="imgs/gui_example.png" width="800"/>
</div>

## 🚀 Quick Start

### Option 1 — PyPottery Suite Launcher (recommended)

The easiest way to get started, no Python installation required.

<p align="center">
  <a href="https://github.com/lrncrd/PyPottery/releases/latest">
    <img src="https://img.shields.io/badge/Download-PyPottery%20Launcher-667eea?style=for-the-badge&logoColor=white" alt="Download Launcher">
  </a>
</p>

1. Grab the installer for your OS from [Releases](https://github.com/lrncrd/PyPottery/releases/latest)
2. Run it (Windows) or drag-to-Applications (macOS) — no Python install required
3. Launch PyPotteryInk from the suite launcher; updates are handled automatically

### Option 2 — Manual installation (from source)

For developers, or anyone who wants to run the app on its own:

```bash
# Clone repository
git clone https://github.com/lrncrd/PyPotteryInk.git
cd PyPotteryInk

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
# Then open http://127.0.0.1:5003 in your browser
```

Models are downloaded from the **Model Management** tab of the interface. A one-step installer that also creates a virtual environment is available too: `python install.py`.

## 📋 System Requirements

- **Python**: 3.11+
- **Operating System**: Windows 10/11, macOS 11+, Linux (Ubuntu 20.04+)
- **CPU / RAM**: 4+ cores, 8GB RAM (16GB recommended)
- **GPU** (optional but strongly recommended): NVIDIA GTX 1060 6GB or better (CUDA, FP16), or Apple Silicon M1/M2/M3 with 8GB+ unified memory (MPS, FP32). CPU-only works but is significantly slower
- **Storage**: 5GB free for models and processing

Benchmarks per GPU are in the [Model Zoo](https://lrncrd.github.io/PyPottery/pypotteryink/model_zoo.html) page.

## 🎯 Usage

1. **Create a project** in the *Projects* tab and **add your drawings** (files or a whole folder). Every other tab works on the drawings of the open project.
2. **Check your hardware** in the *Hardware Check* tab
3. *(Optional)* **Preprocess**: bring brightness and contrast close to the training data; the original is kept
4. **Test settings** on up to five drawings in *Model Diagnostics*
5. **Batch ink** the drawings and follow the real-time progress

For the full walkthrough, see the **[Usage Guide](https://lrncrd.github.io/PyPottery/pypotteryink/usage.html)**. Something not working? See the [Getting Started guide](https://lrncrd.github.io/PyPottery/pypotteryink/index.html#troubleshooting) and the tips in [Advanced](https://lrncrd.github.io/PyPottery/pypotteryink/advanced.html).

## ☁️ Cloud Inking (beta)

The *Cloud Inking* tab is a second, optional workflow next to the local one. Instead of the fine-tuned pix2pix-turbo models it sends each drawing to a general-purpose image-editing model (GPT Image 2, or any other OpenRouter model id) and returns an ink drawing of the same size, optionally registered onto the pencil lines.

- **No GPU, no model download**: you only need an [OpenRouter](https://openrouter.ai/keys) API key and credits. A drawing costs roughly 0.05 $ with GPT Image 2; the real cost of every image is shown while it runs and saved in the log.
- **Stippling style**: *Fine* (small dots) or *Coarse* (larger, bolder dots), plus 1-4 versions per drawing, a stop-at-budget limit, an option to keep the scale bar of the drawing and an optional reference drawing to show the style you want (a pencil drawing with its inked version, a sheet with both, or just one inked drawing to copy the style from). In our benchmark a reference did not improve GPT Image 2 on average, and it is sent to the provider like the drawings.
- **Your drawings leave the computer**: each image is sent to OpenRouter and to the company that runs the model. The API key stays in memory for the session and is never saved. The local workflow in the other tabs stays fully offline, and remains the right choice for unpublished material you cannot share.
- Only GPT Image 2 is offered by default because it gave the best results in our benchmark; models you add by id were not tested and were mostly worse.

## 📁 Projects

Everything happens inside a project: open one (or create it) in the *Projects* tab before using the other tabs.

- **One library per project**: drawings are added once (files, a folder, or dragged onto the page) and copied into the project, so a project never mixes drawings from elsewhere. The same image added twice is recognised by its content and not copied again; a different image with the same name gets a numbered name.
- **Every tab picks from the library**: Preprocessing, Model Diagnostics, Batch Inking and Cloud Inking show the project's drawings as a grid to select from. In the two inking tabs the default view is *To ink with these settings*: drawings already inked with the settings on screen are left out, *Already inked* shows them, and each tile tells when a drawing was inked only with other settings (hover it to see which).
- **Preprocessing keeps the original**: it makes a corrected version next to it, used for inking when *Use the preprocessed version* is on. Drawings already within range get no corrected version. Statistics files you add or calculate are saved in the project.
- **One folder per settings**: results go to `projects/<project>/outputs/local/<settings>` or `.../cloud/<settings>`, for example `6h-MCG-Model_p512_o64_c1_x1`, with `_pre` added when the preprocessed version was used. The same settings replace only their own earlier results; other settings never overwrite each other.
- **External copy (optional)**: set a second folder in the project settings, such as a shared drive, and every run is also copied there in a folder with the same name. The project always keeps its own copy, so an unreachable drive only shows a warning.
- **Run history**: every run is listed with its parameters, folders, failed drawings and, for cloud runs, the cost. The style reference of a cloud run is kept with the project. The API key is never saved.
- Projects live in the `projects/` folder, the same layout as the other PyPottery apps, so the Launcher's backup and restore includes them.

## 🤖 Available Models

| Model | Description | Download |
|-------|-------------|------|
| **10k Model** | General-purpose model for pottery drawings | [Download](https://huggingface.co/lrncrd/PyPotteryInk/resolve/main/model_10k.pkl?download=true) |
| **6h-MCG Model** | High-quality model for Bronze Age drawings | [Download](https://huggingface.co/lrncrd/PyPotteryInk/resolve/main/6h-MCG.pkl?download=true) |
| **6h-MC Model** | High-quality model for Protohistoric and Historic drawings | [Download](https://huggingface.co/lrncrd/PyPotteryInk/resolve/main/6h-MC.pkl?download=true) |
| **4h-PAINT Model** | Tailored model for Historic and painted pottery | [Download](https://huggingface.co/lrncrd/PyPotteryInk/resolve/main/4h-PAINT.pkl?download=true) |
| **5h-PAPERGRID Model** | Tailored model for paper grid tables (does not support shadows) | [Download](https://huggingface.co/lrncrd/PyPotteryInk/resolve/main/5h_PAPERGRID.pkl?download=true) |

All models are ~38MB and support custom fine-tuning for specific archaeological contexts or styles. Details: [Model Zoo](https://lrncrd.github.io/PyPottery/pypotteryink/model_zoo.html).

## 📊 What's New

See the **[Version History](https://lrncrd.github.io/PyPottery/pypotteryink/version_history.html)** for the full changelog.

## 📢 AI Disclosure and Citation

PyPotteryInk uses Generative AI to translate archaeological pottery drawings into publication-ready illustrations. To promote transparency about the use of Generative AI and proper attribution in scientific research, all users are required to include the following disclosure statement in any publication, presentation, or report that utilizes PyPotteryInk:

```
This research utilized PyPotteryInk (version 2.0) for the AI-assisted translation of [number] pottery drawings. PyPotteryInk is a generative AI tool developed by Lorenzo Cardarelli (https://github.com/lrncrd/PyPotteryInk).
```

Where you need to specify the software version and the number of processed pottery drawings.

### Usage Reporting

By using PyPotteryInk, you agree to:

1. Clearly indicate in your methods section which model was used (e.g., "10k Model", "6h-MCG Model" or a custom model)
2. Specify the number of images processed with PyPotteryInk
3. Include the version number of PyPotteryInk used in your research

### Citation

If you use PyPotteryInk in your research, please cite:

```bibtex
@software{cardarelli2025pypotteryink,
  author = {Cardarelli, Lorenzo},
  title = {PyPotteryInk: Transform archaeological pottery drawings into publication-ready illustrations with AI},
  year = {2025},
  url = {https://github.com/lrncrd/PyPotteryInk},
  version = {2.0}
}
```

or

```bibtex
@article{cardarelli_pypotteryink_2025,
	title = {{PyPotteryInk}: One-step diffusion model for sketch to publication-ready archaeological drawings},
	volume = {74},
	issn = {1296-2074},
	url = {https://www.sciencedirect.com/science/article/pii/S1296207425001268},
	doi = {10.1016/j.culher.2025.06.016},
	shorttitle = {{PyPotteryInk}},
	pages = {300--310},
	journaltitle = {Journal of Cultural Heritage},
	author = {Cardarelli, Lorenzo},
	date = {2025-07-01},
	keywords = {Archaeological drawing, Diffusion models, Generative {AI}, Image-to-image translation, Pottery},
}
```

## 👥 Contributors

<a href="https://github.com/lrncrd/PyPotteryInk/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=lrncrd/PyPotteryInk" />
</a>

## ☕ Support This Project

If you find PyPotteryInk useful for your research, consider supporting its development:

[![Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/lrncrd)

Your support helps maintain and improve this open-source tool for the archaeological community!

---

Developed with ❤️ by [Lorenzo Cardarelli](https://github.com/lrncrd) · Based on [img2img-turbo](https://github.com/GaParmar/img2img-turbo) by GaParmar — the original code is used under its own terms (MIT Licence), and its notice is kept in this repository.
