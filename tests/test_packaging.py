"""The package as users install it: ``models/`` shipped as ``polsess_models``.

The other test files import ``models`` from the source folder. The wheel test
here builds the wheel, installs it into a new virtual environment and loads a
bundle from there, with this checkout out of reach: it catches a file left out
of the wheel, an absolute import that only works in the checkout, and a version
the build cannot read. It runs offline: the new environment borrows torch and
the other dependencies from the site-packages of the one running pytest (not
from a user site), so the dependency list in ``pyproject.toml`` is not
exercised here.
"""

import os
import re
import site
import subprocess
import sys
import venv
from pathlib import Path

import pytest

import models
from tests.test_load_separator import TINY, write_bundle

REPO_ROOT = Path(__file__).resolve().parent.parent

# Run by the new environment's interpreter: argv = venv dir, bundle dir, version.
CHECK_INSTALLED = """
import importlib.metadata, sys
from pathlib import Path
import torch
import polsess_models

venv_dir, bundle_dir, version = sys.argv[1:]
assert Path(polsess_models.__file__).resolve().is_relative_to(Path(venv_dir).resolve()), polsess_models.__file__
assert "models" not in sys.modules
assert polsess_models.__version__ == importlib.metadata.version("polsess-models") == version
assert not polsess_models.MAMBA_AVAILABLE
assert sorted(polsess_models.MODELS) == ["convtasnet", "dprnn", "mossformer2", "sepformer", "tf_mossformer"]

model, info = polsess_models.load_separator(bundle_dir, device="cpu")
with torch.no_grad():
    estimates = model(torch.randn(1, 1600))
assert not model.training
assert estimates.shape == (1, info["n_src"], 1600)
"""


def test_version_is_a_plain_string_literal():
    """hatch reads __version__ from the source text of models/__init__.py, with
    a regex; a computed value would import fine here and break the build."""
    source = (REPO_ROOT / "models" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "(\d+\.\d+\.\d+)"$', source, flags=re.MULTILINE)
    assert match, "__version__ must be a literal 'X.Y.Z' assignment on its own line"
    assert match.group(1) == models.__version__


def test_installed_wheel_loads_a_bundle(tmp_path):
    pytest.importorskip("hatchling")
    dist = tmp_path / "dist"
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(dist)],
        cwd=REPO_ROOT, check=True,
    )
    (wheel,) = dist.glob("polsess_models-*.whl")
    assert wheel.name.startswith(f"polsess_models-{models.__version__}-")

    env_dir = tmp_path / "venv"
    venv.create(env_dir, with_pip=True)
    python = str(env_dir / "bin" / "python")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONNOUSERSITE="1", PIP_DISABLE_PIP_VERSION_CHECK="1")
    subprocess.run(
        [python, "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)],
        check=True, env=env,
    )
    # Only now hand the new environment the running one's packages (torch and
    # the rest), on a .pth file: they come after its own site-packages, so the
    # fresh install shadows any polsess-models installed out there, and pip,
    # run before this, saw nothing it could take for an existing installation.
    purelib = subprocess.run(
        [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        check=True, capture_output=True, text=True, env=env,
    ).stdout.strip()
    (Path(purelib) / "running_environment.pth").write_text(
        "\n".join(site.getsitepackages()) + "\n", encoding="utf-8"
    )

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    model_params = TINY["tf_mossformer"]
    write_bundle(bundle_dir, "tf_mossformer", model_params, models.get_model("tf_mossformer")(**model_params))

    clean = tmp_path / "clean"
    clean.mkdir()
    subprocess.run(
        [python, "-c", CHECK_INSTALLED, str(env_dir), str(bundle_dir), models.__version__],
        cwd=clean, check=True, env=env,
    )
