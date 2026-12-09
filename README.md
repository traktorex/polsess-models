# polsess-models

Speech separation models trained on the Pol-SESS corpus, and the Python package
that loads them.

The models take a single-channel recording in which two people may speak at
once and return one signal per speaker. The main model is trained on mixtures
with background scenes, sound events and reverberation, with the clean speech
of each speaker as the target, so it also removes background and reverberation
from the speech it separates. A second model, trained on the clean variant
of the corpus only, is released for comparison.

This repository accompanies the paper

> Michał Dębski, Mariusz Kleć, Krzysztof Szklanny, "Diarization-Guided Speech
> Separation for Improving Automatic Speech Recognition in Conversational Audio
> Recordings". The journal and DOI will be added on publication.

## Quick start

Install the package (Python 3.10 or newer; PyTorch is installed with it):

```bash
pip install "polsess-models @ git+https://github.com/traktorex/polsess-models@polsess-models-v0.1.4"
```

Download a model from the [Releases](https://github.com/traktorex/polsess-models/releases)
page and unpack it. A model is a folder with two files, `weights.safetensors`
and `separator.json`.

```python
import torch
from polsess_models import load_separator

model, info = load_separator("tf-mossformer-s-16k", device="cuda")   # the unpacked folder

mixture = torch.randn(1, 32000, device="cuda")   # [batch, time]: mono audio at info["sample_rate"]
with torch.no_grad():
    estimates = model(mixture)                    # [batch, 2, time]: two signals
```

`info` is the content of `separator.json`: the sampling rate the model expects
(`sample_rate`), the number of output signals (`n_src`), the architecture and
its parameters, and the epoch and validation score of the checkpoint the weights
come from. `device="cpu"` works as well.

A model with more than one output, as both released models are, returns
`[batch, n_src, time]`; a model with one output (`n_src` 1) returns
`[batch, time]`, with no source axis.

Input must be mono and at the model's sampling rate; resample it first if it is
not. The order of the two output signals is arbitrary and may differ from one
recording to the next.

## Released models

| Model | Architecture | Sampling rate | Parameters | Download | Model card |
|---|---|---|---|---|---|
| `tf-mossformer-s-16k` | TF-MossFormer (S) | 16 kHz | 5.9 M | [zip, 22 MB](https://github.com/traktorex/polsess-models/releases/download/tf-mossformer-s-16k/tf-mossformer-s-16k.zip) | [model_cards/tf-mossformer-s-16k.md](model_cards/tf-mossformer-s-16k.md) |
| `tf-mossformer-s-16k-c-only` | TF-MossFormer (S) | 16 kHz | 5.9 M | [zip, 22 MB](https://github.com/traktorex/polsess-models/releases/download/tf-mossformer-s-16k-c-only/tf-mossformer-s-16k-c-only.zip) | [model_cards/tf-mossformer-s-16k-c-only.md](model_cards/tf-mossformer-s-16k-c-only.md) |

`tf-mossformer-s-16k` is the separation model of the paper, trained on all
variants of the corpus. `tf-mossformer-s-16k-c-only` ("C-only" in the paper)
has the same architecture and recipe but was trained on the clean variant only;
it is the paper's comparison model and is not meant for noisy or reverberant
recordings.

## Long recordings

A model separates the audio it is given in one pass. Memory use grows faster
than the length of the input, because attention is computed between all pairs
of frames. In the paper the model is applied to windows of 4 s. Code for cutting
a long recording into windows and joining the results is not part of this
package.

## What the package contains

`polsess_models` holds the architecture code and the loaders, nothing else:

- `load_separator(folder, device)` loads a released model;
- `load_model_for_inference(checkpoint, device)` loads a `.pt` checkpoint
  written by the training code. It unpickles the file, and unpickling a
  crafted file runs arbitrary code: use it on checkpoints you trust only.
  Released models do not need it;
- the architectures: ConvTasNet, DPRNN and SepFormer (wrappers over
  [SpeechBrain](https://github.com/speechbrain/speechbrain)), MossFormer2 and
  TF-MossFormer. Weights are released for TF-MossFormer only.

TF-MossFormer was re-implemented from its paper
([arXiv:2607.21128](https://arxiv.org/abs/2607.21128)), for which no code has
been released; it builds on a copy of
[TF-Locoformer](https://github.com/merlresearch/tf-locoformer). The package was
tested with PyTorch 2.14.

The training code is in a separate repository: [polsess-training](https://github.com/traktorex/polsess-training).

## Running the tests

```bash
git clone https://github.com/traktorex/polsess-models && cd polsess-models
pip install ".[test]"
pytest
```

Install with `pip install .`; editable installs (`pip install -e .`) are not
supported, because the package directory is renamed at build time.

## Licences

- **Code** (this repository): Apache License 2.0, see [LICENSE](LICENSE).
  Third-party code included here keeps its own licence file next to it (all
  Apache-2.0, plus one MIT notice); see [THIRD_PARTY.md](THIRD_PARTY.md).
- **Model weights** (the files on the Releases page):
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Several of
  the datasets the training corpus is built from allow non-commercial use only;
  each model card lists the datasets its model was trained on.

## Citation

If you use the models or the package, please cite the paper named at the top of
this page. A BibTeX entry will be added on publication.
