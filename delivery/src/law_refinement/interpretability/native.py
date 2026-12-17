"""Frozen EMA loading and the original laboratory backbone/sampler."""
from pathlib import Path
from types import ModuleType
from typing import Any
import os
import sys
import torch
from omegaconf import OmegaConf
from tokenizers import Tokenizer
from law_refinement.paths import DATA_CACHE, LAB, SHIMS  # LAB: the lab's LAW code (external/law)

def tokenizer_path():
    path = os.environ.get("LAW_TOKENIZER_PATH")
    if not path:
        path = str(DATA_CACHE / "tokenizer/tokenizer.json")
    result = Path(path)
    if not result.is_file():
        raise FileNotFoundError("Pass --tokenizer /path/to/tokenizer.json for mathematics")
    return result

def import_law():
    # Load the actual LAW backbone and sampler without importing unrelated training stacks.
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(SHIMS), str(LAB)]  # flash-attn stand-in (src/shims), then the lab's modules
    models = ModuleType("models")
    models.__path__ = [str(LAB / "models")]
    sys.modules["models"] = models
    # The LAW sampler never calls the helpers in utils used by other samplers.
    sys.modules["utils"] = ModuleType("utils")
    from models.dit_loop import LoopDiT
    from samplers import LAWSampler
    return LoopDiT, LAWSampler


class IgnoredMetadata:
    """Discard serialized training configuration and tokenizer metadata."""

    def __new__(cls, *_args):
        return super().__new__(cls)

    def __init__(self, *_args):
        pass

    def __setstate__(self, _state):
        pass


def plain_dict(_factory=None):
    # OmegaConf's metadata contains defaultdicts. Their defaults are unused here.
    return {}


def read_checkpoint(path):
    metadata = (
        "dataloader.VocabSizeTokenizerWrapper", "omegaconf.dictconfig.DictConfig",
        "dataloader.MazeTokenizer",
        "dataloader.SudokuTokenizer",
        "omegaconf.listconfig.ListConfig", "omegaconf.base.Metadata",
        "omegaconf.base.ContainerMetadata", "omegaconf.nodes.AnyNode",
        "transformers.models.gpt2.tokenization_gpt2_fast.GPT2TokenizerFast",
        "tokenizers.AddedToken", "tokenizers.models.Model", "tokenizers.Tokenizer",
    )
    with torch.serialization.safe_globals([dict, list, int, Any, (plain_dict, "collections.defaultdict")]
                                          + [(IgnoredMetadata, name) for name in metadata]):
        return torch.load(path, mmap=True, map_location="cpu", weights_only=True)


class Model:
    """The inputs required by the lab's LAWSampler for the log-linear schedule."""

    device = torch.device("cpu")
    dtype = torch.float32
    num_tokens = 512

    def __init__(self, checkpoint, backbone_type, model_config="small-loop", num_tokens=512):
        self.num_tokens = num_tokens
        cfg = OmegaConf.create(dict(
            model=OmegaConf.load(LAB / "configs" / "model" / f"{model_config}.yaml"),
            algo=OmegaConf.load(LAB / "configs/algo/law.yaml"),
        ))
        cfg.model.length = self.num_tokens
        original = {k.removeprefix("backbone."): v for k, v in checkpoint["state_dict"].items()
                    if k.startswith("backbone.")}
        self.vocab_size = original["vocab_embed.embedding"].shape[0]
        with torch.device("meta"):
            net = backbone_type(cfg, self.vocab_size)
        ema = checkpoint["ema"]["shadow_params"]
        names = list(net.named_parameters())
        if len(ema) != len(names):
            raise ValueError("Unexpected EMA parameter count")
        for (name, param), value in zip(names, ema):
            if value.shape != param.shape or original[name].dtype != value.dtype:
                raise ValueError(f"Unexpected shape or dtype for EMA parameter {name}")
            original[name] = value
        net.load_state_dict(original, strict=True, assign=True)
        self.backbone = net.eval()

    def prior_sample(self, *shape):
        return torch.randint(self.vocab_size, shape)

    @staticmethod
    def noise(t):
        return -0.999 * torch.ones_like(t), 0.001 + 0.999 * (1 - t)

    @staticmethod
    def _sigma_from_alphat(alpha):
        return -alpha.log()

    @staticmethod
    def _process_sigma(sigma):
        return sigma.mean(-1)



def decode(ids, tokenizer):
    ids = ids.tolist()
    eos = tokenizer.token_to_id("<|endoftext|>")
    if eos in ids:
        ids = ids[:ids.index(eos)]
    return tokenizer.decode(ids, skip_special_tokens=True)
