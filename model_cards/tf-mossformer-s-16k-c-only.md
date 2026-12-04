# tf-mossformer-s-16k-c-only

A two-speaker speech separation model for 16 kHz mono audio, trained only on
the clean variant of the revised Pol-SESS corpus: two speakers, without
background or reverberation. It is the comparison model ("C-only") of the paper

> Michał Dębski, Mariusz Kleć, Krzysztof Szklanny, "Diarization-Guided Speech
> Separation for Improving Automatic Speech Recognition in Conversational Audio
> Recordings". The journal and DOI will be added on publication.

It is released so that the paper's comparison of training data can be
repeated. For separating real recordings, use
[tf-mossformer-s-16k](tf-mossformer-s-16k.md), which was trained on all
variants of the corpus.

| | |
|---|---|
| Architecture | TF-MossFormer, size S ([arXiv:2607.21128](https://arxiv.org/abs/2607.21128)), re-implemented from the paper |
| Parameters | 5.92 M |
| Input | mono audio at 16 kHz, `[batch, time]` |
| Output | two signals, `[batch, 2, time]`, in arbitrary order |
| STFT | window 256 samples (16 ms), hop 128 samples (8 ms) |
| Files | `weights.safetensors` (23.7 MB), `separator.json` |
| SHA-256 of `weights.safetensors` | `fe8209e85b9438c8b2bf4b0420f059786a06769baf157ea8299bdfce4b68fbdf` |
| Loading | `polsess_models.load_separator`, package version 0.1.1 or newer |
| Licence of the weights | CC BY-NC 4.0 |

## Use

```python
from polsess_models import load_separator

model, info = load_separator("tf-mossformer-s-16k-c-only", device="cuda")
estimates = model(mixture)      # mixture: [batch, time] at 16 kHz
```

Installation and a complete example are in the repository's README.

## Training

The recipe is that of [tf-mossformer-s-16k](tf-mossformer-s-16k.md) except
for the training data and what the learning-rate schedule follows.

- **Data.** The 128,000 two-speaker mixtures of the revised Pol-SESS corpus at
  16 kHz, all used in their clean variant only (C): the speech of the two
  speakers, without background scene, sound event or reverberation.
- **Targets.** The clean speech of each speaker.
- **Speaker-activity patterns.** Starting with epoch 3, each training mixture
  takes one of four patterns: the mixture unchanged, with both speakers
  throughout (40 %); a turn with overlap, in which one speaker starts and the
  other stops 0.1 to 2 s later (25 %); a turn with a gap of 0.2 to 1.5 s
  between the speakers (10 %); one speaker only (25 %). The background-only
  pattern of tf-mossformer-s-16k does not occur, because the clean variant has
  no background; its share goes to one speaker only. In half of the mixtures
  with two speakers, one speaker is in addition attenuated by up to 10 dB.
- **Loss.** Thresholded source-aggregated SDR (SA-tSDR), threshold 30 dB, with
  permutation-invariant training.
- **Optimisation.** AdamW, learning rate 2.5e-4 with 4,000 warm-up steps,
  halved after two epochs without improvement of the validation score on the
  clean variant; batch size 1; weight decay 0.01; seed 42.
- **Checkpoint.** Epoch 22, the checkpoint used in the paper (`separator.json`
  counts epochs from 0 and says 21).
  Its validation score, 19.75 dB, is the SI-SDR improvement on the clean
  variant of the 1,000 validation mixtures. It is not comparable with the
  16.94 dB of tf-mossformer-s-16k, which is a mean over all eight variants.

Results on the test set, per variant, and on recordings of real conversations
are reported in the paper, side by side with those of tf-mossformer-s-16k.

## Intended use and limits

- Research on the effect of training data on speech separation, in
  particular reproducing the paper's comparison.
- The model has seen neither background sounds nor reverberation in training;
  on noisy or reverberant input it separates considerably worse than
  tf-mossformer-s-16k.
- At most two speakers. With one speaker, the model was trained to keep the
  unused output close to silent.
- The speech is read speech in Polish, French, Spanish, Italian, Portuguese and
  English.
- 16 kHz mono input only. Audio at another rate has to be resampled first.
- When a recording is processed in windows, the outputs of consecutive windows
  have to be matched by the caller.

## Licence and data sources

The weights are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), the licence of
tf-mossformer-s-16k, whose training data includes datasets that permit
non-commercial use only. They may be used, shared and adapted for non-commercial
purposes, with attribution.

The clean variant consists of the speech layers of the corpus, which come from
the datasets below.

| Dataset | Used for | Licence |
|---|---|---|
| Polish Read Speech corpus (CLARIN-PL) | speech | CC BY 3.0 per the CLARIN-PL repository record ([hdl.handle.net/11321/236](http://hdl.handle.net/11321/236)); the authors' licence file states CLARIN PUB+BY+INF+NORED |
| Multilingual LibriSpeech (Polish, French, Spanish, Italian, Portuguese) | speech | CC BY 4.0 |
| LibriSpeech | speech | CC BY 4.0 |

References:

- Pol-SESS: M. Kleć, K. Szklanny, A. Wieczorkowska, "A solution for developing
  corpora for Polish speech enhancement in complex acoustic environments," in
  *Advances in Information Systems Development*, 2025, pp. 125–143,
  doi:10.1007/978-3-031-87880-0_7.
- Polish Read Speech corpus: D. Koržinek, K. Marasek, Ł. Brocki, K. Wołk,
  "Polish read speech corpus for speech tools and services," in *Selected
  Papers from the CLARIN Annual Conference 2016*, 2017, pp. 54–62.
- Multilingual LibriSpeech: V. Pratap, Q. Xu, A. Sriram, G. Synnaeve,
  R. Collobert, "MLS: A large-scale multilingual dataset for speech research,"
  in *Proc. Interspeech*, 2020, doi:10.21437/Interspeech.2020-2826.
- LibriSpeech: V. Panayotov, G. Chen, D. Povey, S. Khudanpur, "LibriSpeech: An
  ASR corpus based on public domain audio books," in *Proc. IEEE ICASSP*, 2015,
  doi:10.1109/ICASSP.2015.7178964.

## Citation

If you use this model, please cite the paper named at the top of this page. A
BibTeX entry will be added on publication.
