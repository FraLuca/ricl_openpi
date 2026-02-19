import dataclasses
import logging
import re
from typing import Protocol, runtime_checkable

import flax.traverse_util
import numpy as np

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.download as download

logger = logging.getLogger(__name__)


@runtime_checkable
class WeightLoader(Protocol):
    def load(self, params: at.Params) -> at.Params:
        """Loads the model weights.

        Args:
            params: Parameters of the model. This is a nested structure of array-like objects that
                represent the model's parameters.

        Returns:
            Loaded parameters. The structure must be identical to `params`. If returning a subset of
            the parameters the loader must merge the loaded parameters with `params`.
        """


@dataclasses.dataclass(frozen=True)
class NoOpWeightLoader(WeightLoader):
    def load(self, params: at.Params) -> at.Params:
        return params


@dataclasses.dataclass(frozen=True)
class CheckpointWeightLoader(WeightLoader):
    """Loads an entire set of weights from a checkpoint.

    Compatible with:
      trained checkpoints:
        example: "./checkpoints/<config>/<exp>/<step>/params"
      released checkpoints:
        example: "s3://openpi-assets/checkpoints/<model>/params"
    """

    params_path: str
    allow_partial: bool = False

    def load(self, params: at.Params) -> at.Params:
        if self.params_path.endswith(".safetensors"):
            raise ValueError(
                "CheckpointWeightLoader expects an Orbax/OpenPI checkpoint directory (e.g. .../params), "
                f"but got a safetensors file: {self.params_path}"
            )
        # We are loading np.ndarray and relying on the training code to properly convert and shard the params.
        loaded_params = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
        # In strict mode, we only fill missing LoRA params. In partial mode, we fill all missing
        # params from the reference tree and skip any shape-mismatched loaded params.
        return _merge_params(
            loaded_params,
            params,
            missing_regex=".*" if self.allow_partial else ".*lora.*",
            allow_shape_mismatch=self.allow_partial,
        )


@dataclasses.dataclass(frozen=True)
class PaliGemmaWeightLoader(WeightLoader):
    """Loads weights from the official PaliGemma checkpoint.

    This will overwrite existing weights with similar names while keeping all extra weights intact.
    This allows us to support the action expert which is used by the Pi0 model.
    """

    def load(self, params: at.Params) -> at.Params:
        path = download.maybe_download(
            "gs://vertex-model-garden-paligemma-us/paligemma/pt_224.npz", gs={"token": "anon"}
        )
        with path.open("rb") as f:
            flat_params = dict(np.load(f, allow_pickle=False))
        loaded_params = {"PaliGemma": flax.traverse_util.unflatten_dict(flat_params, sep="/")["params"]}
        # Add all missing weights.
        return _merge_params(loaded_params, params, missing_regex=".*")


def _merge_params(
    loaded_params: at.Params,
    params: at.Params,
    *,
    missing_regex: str,
    allow_shape_mismatch: bool = False,
) -> at.Params:
    """Merges the loaded parameters with the reference parameters.

    Args:
        loaded_params: The parameters to merge.
        params: The reference parameters.
        missing_regex: A regex pattern for all missing keys that should be merged from the reference parameters.

    Returns:
        A new dictionary with the merged parameters.
    """
    flat_ref = flax.traverse_util.flatten_dict(params, sep="/")
    flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep="/")

    # First, take all weights that are a subset of the reference weights.
    result = {}
    shape_mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    for k, v in flat_loaded.items():
        if k in flat_ref:
            if hasattr(v, "shape") and hasattr(flat_ref[k], "shape") and tuple(v.shape) != tuple(flat_ref[k].shape):
                shape_mismatches.append((k, tuple(v.shape), tuple(flat_ref[k].shape)))
                if allow_shape_mismatch:
                    continue
                continue
            result[k] = v.astype(flat_ref[k].dtype)

    if shape_mismatches and not allow_shape_mismatch:
        preview = ", ".join([f"{k}: loaded={src} expected={dst}" for k, src, dst in shape_mismatches[:5]])
        raise ValueError(
            "Shape mismatch while loading checkpoint params. "
            f"Set allow_partial=True to skip mismatched keys. First mismatches: {preview}"
        )
    if shape_mismatches and allow_shape_mismatch:
        logger.warning(
            "Skipping %d shape-mismatched checkpoint keys (allow_partial=True). First mismatches: %s",
            len(shape_mismatches),
            ", ".join([f"{k}: loaded={src} expected={dst}" for k, src, dst in shape_mismatches[:5]]),
        )

    # Then, merge any missing weights as defined by the missing regex.
    pattern = re.compile(missing_regex)
    for k in {k for k in flat_ref if pattern.fullmatch(k)}:
        if k not in result:
            result[k] = flat_ref[k]

    return flax.traverse_util.unflatten_dict(result, sep="/")
