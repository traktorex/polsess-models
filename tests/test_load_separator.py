"""Round trip of an inference bundle through ``load_separator``.

Builds a tiny TF-MossFormer and a tiny MossFormer2, writes each as a bundle
(``weights.safetensors`` + ``separator.json``) and loads it back. Needs nothing
outside ``models/``, so it also runs in the published polsess-models repository.
"""

import json

import pytest
import torch
from safetensors.torch import save_file

from models import get_model
from models.inference import load_separator

TINY = {
    "tf_mossformer": dict(
        C=2, D=16, num_blocks=1, ffn_hidden_dim=32, n_heads=2, num_groups=2,
        window_t=5, window_f=3, n_fft=64, hop_length=32,
    ),
    "mossformer2": dict(N=32, kernel_size=16, num_blocks=1, C=2),
}


def write_bundle(folder, model_type, model_params, model):
    # Cloned tensors: safetensors refuses buffers that share memory, as the
    # rotary-embedding buffers do.
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(folder / "weights.safetensors"))
    meta = {
        "format_version": 1,
        "model_type": model_type,
        "model_params": model_params,
        "sample_rate": 16000,
        "n_src": 2,
    }
    (folder / "separator.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("model_type", sorted(TINY))
def test_bundle_round_trip(tmp_path, model_type):
    torch.manual_seed(0)
    model = get_model(model_type)(**TINY[model_type]).eval()
    write_bundle(tmp_path, model_type, TINY[model_type], model)

    loaded, info = load_separator(str(tmp_path), device="cpu")

    assert not loaded.training
    assert info["sample_rate"] == 16000 and info["n_src"] == 2
    mixture = torch.randn(1, 1600)
    with torch.no_grad():
        expected = model(mixture)
        estimates = loaded(mixture)
    assert estimates.shape == (1, 2, 1600)
    assert torch.equal(estimates, expected)


def test_missing_bundle_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="Not a separator bundle"):
        load_separator(str(tmp_path), device="cpu")
