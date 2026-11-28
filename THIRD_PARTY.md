# Third-party code

Attribution for third-party and adapted code in this repository, and for the
external model libraries it depends on at runtime. Licence texts for vendored
code are kept next to the code, as listed below.

## Vendored / adapted source code

| Path | Upstream | Licence | Local changes |
|---|---|---|---|
| `models/mossformer2/` | [ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio) (`train/speech_separation/models/mossformer2/`), fetched 2026-06-02. Upstream's own sources, as its file headers state: SpeechBrain's `dual_path.py` (Apache-2.0) for `mossformer2.py`, [lucidrains/FLASH-pytorch](https://github.com/lucidrains/FLASH-pytorch) (MIT) for `mossformer2_block.py`, and a layer-normalisation file © 2018 Northwestern Polytechnical University | Apache-2.0 — `models/mossformer2/LICENSE`; the MIT notice of FLASH-pytorch — `models/mossformer2/LICENSE-FLASH-pytorch` | relative imports; rotary seq-len cache disabled for `torch.compile`; an `attn_dropout` argument threaded through the constructors of `mossformer2.py`; edits listed in each file header. `__init__.py` is the project wrapper. |
| `models/tf_mossformer/` | [merlresearch/tf-locoformer](https://github.com/merlresearch/tf-locoformer) (`standalone/tflocoformer_separator.py`), fetched 2026-07-18 | Apache-2.0 (MERL) — `models/tf_mossformer/LICENSE` | `tf_locoformer_blocks.py` is the upstream file with five enumerated edits (header): pluggable attention module; `torch.backends.cuda.sdp_kernel` → `torch.nn.attention.sdpa_kernel`; `torch.cuda.amp.autocast` → `torch.amp.autocast("cuda")` on `RMSGroupNorm`; the fp32-forced encoder/decoder cast their activations to the weight dtype so the model runs under bf16 autocast; rotary seq-len cache disabled for `torch.compile`; `local_global_attention.py` and `__init__.py` are original code implementing TF-MossFormer (arXiv:2607.21128), for which no upstream code exists. |
| `models/{conv_tasnet,dprnn,sepformer}.py` | thin wrappers over [SpeechBrain](https://github.com/speechbrain/speechbrain) lobes (pip dependency, not vendored) | Apache-2.0 | — |

## Licensing

The repository's own code is under Apache-2.0 (`LICENSE`); vendored trees keep
their upstream licence files next to them.
