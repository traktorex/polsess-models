# tf-mossformer-s-16k

A two-speaker speech separation model for 16 kHz mono audio, trained on the
revised Pol-SESS corpus. It is the separation model of the paper

> Michał Dębski, Mariusz Kleć, Krzysztof Szklanny, "Diarization-Guided Speech
> Separation for Improving Automatic Speech Recognition in Conversational Audio
> Recordings". The journal and DOI will be added on publication.

| | |
|---|---|
| Architecture | TF-MossFormer, size S ([arXiv:2607.21128](https://arxiv.org/abs/2607.21128)), re-implemented from the paper |
| Parameters | 5.92 M |
| Input | mono audio at 16 kHz, `[batch, time]` |
| Output | two signals, `[batch, 2, time]`, in arbitrary order |
| STFT | window 256 samples (16 ms), hop 128 samples (8 ms) |
| Files | `weights.safetensors` (23.7 MB), `separator.json` |
| SHA-256 of `weights.safetensors` | `996b22a4ed101f39cb8df6b860b7c142115c2d04a8f9afffd7e033720e7d6556` |
| Loading | `polsess_models.load_separator`, package version 0.1.1 or newer |
| Licence of the weights | CC BY-NC 4.0 |

## Use

```python
from polsess_models import load_separator

model, info = load_separator("tf-mossformer-s-16k", device="cuda")
estimates = model(mixture)      # mixture: [batch, time] at 16 kHz
```

Installation and a complete example are in the repository's README.

## Training

- **Data.** 128,000 two-speaker mixtures of the revised Pol-SESS corpus at
  16 kHz. A mixture consists of the speech of two speakers, a background scene,
  a sound event and, for indoor scenes, reverberation. Each layer is stored
  separately, and in every epoch one variant of each mixture is drawn (MM-IPC),
  from clean two-speaker speech to the full mixture: one of five variants for
  an indoor mixture, one of four for an outdoor one, eight in total.
- **Targets.** The clean, non-reverberant speech of each speaker. The model
  therefore removes background and reverberation as well as separating the
  speakers.
- **Speaker-activity patterns.** Starting with epoch 3, each training mixture
  takes one of five patterns: the mixture unchanged, with both speakers
  throughout (40 %); a turn with overlap, in which one speaker starts and the
  other stops 0.1 to 2 s later (25 %); a turn with a gap of 0.2 to 1.5 s
  between the speakers (10 %); one speaker only (20 %); no speaker, background
  only (5 %). In half of the mixtures with two speakers, one speaker is in
  addition attenuated by up to 10 dB. The shares are the configured ones: a
  background-only draw on the clean variant, which has no background, becomes
  one speaker only.
- **Loss.** Thresholded source-aggregated SDR (SA-tSDR), threshold 30 dB, with
  permutation-invariant training.
- **Optimisation.** AdamW, learning rate 2.5e-4 with 4,000 warm-up steps,
  halved after two epochs without improvement of the validation score; batch size 1; weight decay
  0.01; seed 42.
- **Checkpoint.** Epoch 36 (`separator.json` counts epochs from 0 and says 35).
  Its validation score, 16.94 dB, is the mean over the eight variants of the
  SI-SDR improvement on the validation set of 1,000 mixtures, each variant
  scored on the mixtures that admit it.

Results on the test set and on recordings of real conversations are reported
in the paper.

## Intended use and limits

- Research on speech separation and on recognition of overlapped speech.
- At most two speakers. With one speaker, or none, the model was trained to
  keep the unused output close to silent.
- Trained on simulated mixtures. The speech is read speech in Polish, French,
  Spanish, Italian, Portuguese and English.
- 16 kHz mono input only. Audio at another rate has to be resampled first.
- The model has no notion of who a speaker is beyond the audio it is given:
  when a recording is processed in windows, the outputs of consecutive windows
  have to be matched by the caller.

## Licence and data sources

The weights are released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): they may be
used, shared and adapted for non-commercial purposes, with attribution.

The training corpus is built from the datasets below. Four of them permit
non-commercial use only, which is why the weights carry the same restriction.

| Dataset | Used for | Licence |
|---|---|---|
| Polish Read Speech corpus (CLARIN-PL) | speech | CC BY 3.0 per the CLARIN-PL repository record ([hdl.handle.net/11321/236](http://hdl.handle.net/11321/236)); the authors' licence file states CLARIN PUB+BY+INF+NORED |
| Multilingual LibriSpeech (Polish, French, Spanish, Italian, Portuguese) | speech | CC BY 4.0 |
| LibriSpeech | speech | CC BY 4.0 |
| TUT Acoustic Scenes 2017 | background scenes | Tampere University licence, non-commercial use only |
| TAU Urban Acoustic Scenes 2019 | background scenes | Tampere University licence, non-commercial use only |
| WHAM! noise | background scenes | CC BY-NC 4.0 |
| ESC-50 | sound events | CC BY-NC 3.0 |
| FSD50K | sound events | CC BY 4.0 as a dataset; individual clips CC0, CC BY, CC BY-NC or Sampling+ |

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
- TUT Acoustic Scenes 2017: A. Mesaros, T. Heittola, T. Virtanen, "TUT database
  for acoustic scene classification and sound event detection," in *Proc.
  EUSIPCO*, 2016, doi:10.1109/EUSIPCO.2016.7760424.
- TAU Urban Acoustic Scenes 2019: A. Mesaros, T. Heittola, T. Virtanen, "A
  multi-device dataset for urban acoustic scene classification," in *Proc.
  DCASE Workshop*, 2018, pp. 9–13.
- WHAM!: G. Wichern et al., "WHAM!: Extending speech separation to noisy
  environments," in *Proc. Interspeech*, 2019,
  doi:10.21437/Interspeech.2019-2821.
- ESC-50: K. J. Piczak, "ESC: Dataset for environmental sound classification,"
  in *Proc. 23rd ACM Int. Conf. Multimedia*, 2015, doi:10.1145/2733373.2806390.
- FSD50K: E. Fonseca, X. Favory, J. Pons, F. Font, X. Serra, "FSD50K: An open
  dataset of human-labeled sound events," *IEEE/ACM Trans. Audio, Speech, Lang.
  Process.*, vol. 30, 2022, doi:10.1109/TASLP.2021.3133208.

## Citation

If you use this model, please cite the paper named at the top of this page. A
BibTeX entry will be added on publication.
