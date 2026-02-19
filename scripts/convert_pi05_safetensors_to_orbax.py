"""Convert a PI0.5 PyTorch safetensors checkpoint into an Orbax/JAX params checkpoint.

This script does not modify the source .safetensors file.
It writes a new checkpoint directory that can be used with:
`weight_loaders.CheckpointWeightLoader("<output_dir>/params")`.
"""

import dataclasses
import json
import os
import pathlib
from typing import Any

from flax import nnx
from flax import traverse_util
import jax
import numpy as np
import orbax.checkpoint as ocp
from safetensors import safe_open
import torch
import tyro

from openpi.training import config as _config


def _to_np_map(path: pathlib.Path) -> dict[str, np.ndarray]:
    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k).detach().cpu()
            # NumPy does not support bfloat16 directly.
            if t.dtype == torch.bfloat16:
                t = t.to(torch.float32)
            tensors[k] = t.numpy()
    return tensors


def _stack(arrays: list[np.ndarray], axis: int = 0) -> np.ndarray:
    return np.stack(arrays, axis=axis)


def _required(pt: dict[str, np.ndarray], key: str) -> np.ndarray:
    if key not in pt:
        raise KeyError(f"Missing required key in safetensors: {key}")
    return pt[key]


def _set(mapped: dict[str, np.ndarray], key: str, value: np.ndarray):
    mapped[key] = value


def _map_projection_params(pt: dict[str, np.ndarray], mapped: dict[str, np.ndarray]) -> None:
    _set(mapped, "action_in_proj/kernel", _required(pt, "action_in_proj.weight").T)
    _set(mapped, "action_in_proj/bias", _required(pt, "action_in_proj.bias"))
    _set(mapped, "action_out_proj/kernel", _required(pt, "action_out_proj.weight").T)
    _set(mapped, "action_out_proj/bias", _required(pt, "action_out_proj.bias"))

    if "time_mlp_in.weight" in pt:
        _set(mapped, "time_mlp_in/kernel", _required(pt, "time_mlp_in.weight").T)
        _set(mapped, "time_mlp_in/bias", _required(pt, "time_mlp_in.bias"))
        _set(mapped, "time_mlp_out/kernel", _required(pt, "time_mlp_out.weight").T)
        _set(mapped, "time_mlp_out/bias", _required(pt, "time_mlp_out.bias"))

    # Legacy pi0-style branches are optional and only used if present in the target architecture.
    if "state_proj.weight" in pt:
        _set(mapped, "state_proj/kernel", _required(pt, "state_proj.weight").T)
        _set(mapped, "state_proj/bias", _required(pt, "state_proj.bias"))
    if "action_time_mlp_in.weight" in pt:
        _set(mapped, "action_time_mlp_in/kernel", _required(pt, "action_time_mlp_in.weight").T)
        _set(mapped, "action_time_mlp_in/bias", _required(pt, "action_time_mlp_in.bias"))
        _set(mapped, "action_time_mlp_out/kernel", _required(pt, "action_time_mlp_out.weight").T)
        _set(mapped, "action_time_mlp_out/bias", _required(pt, "action_time_mlp_out.bias"))


def _map_vision_backbone(pt: dict[str, np.ndarray], mapped: dict[str, np.ndarray], num_layers: int = 27) -> None:
    prefix = "paligemma_with_expert.paligemma.model.vision_tower.vision_model"
    _set(
        mapped,
        "PaliGemma/img/embedding/kernel",
        _required(pt, f"{prefix}.embeddings.patch_embedding.weight").transpose(2, 3, 1, 0),
    )
    _set(mapped, "PaliGemma/img/embedding/bias", _required(pt, f"{prefix}.embeddings.patch_embedding.bias"))
    _set(
        mapped,
        "PaliGemma/img/pos_embedding",
        _required(pt, f"{prefix}.embeddings.position_embedding.weight").reshape(1, 256, -1),
    )
    _set(mapped, "PaliGemma/img/Transformer/encoder_norm/scale", _required(pt, f"{prefix}.post_layernorm.weight"))
    _set(mapped, "PaliGemma/img/Transformer/encoder_norm/bias", _required(pt, f"{prefix}.post_layernorm.bias"))

    _set(mapped, "PaliGemma/img/head/kernel", _required(pt, "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight").T)
    _set(mapped, "PaliGemma/img/head/bias", _required(pt, "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.bias"))

    ln0_scale, ln0_bias, ln1_scale, ln1_bias = [], [], [], []
    d0k, d0b, d1k, d1b = [], [], [], []
    k_k, k_b, q_k, q_b, v_k, v_b, o_k, o_b = [], [], [], [], [], [], [], []
    for i in range(num_layers):
        base = f"{prefix}.encoder.layers.{i}"
        ln0_scale.append(_required(pt, f"{base}.layer_norm1.weight"))
        ln0_bias.append(_required(pt, f"{base}.layer_norm1.bias"))
        ln1_scale.append(_required(pt, f"{base}.layer_norm2.weight"))
        ln1_bias.append(_required(pt, f"{base}.layer_norm2.bias"))

        d0k.append(_required(pt, f"{base}.mlp.fc1.weight").T)
        d0b.append(_required(pt, f"{base}.mlp.fc1.bias"))
        d1k.append(_required(pt, f"{base}.mlp.fc2.weight").T)
        d1b.append(_required(pt, f"{base}.mlp.fc2.bias"))

        k_k.append(_required(pt, f"{base}.self_attn.k_proj.weight").T.reshape(1152, 16, 72))
        k_b.append(_required(pt, f"{base}.self_attn.k_proj.bias").reshape(16, 72))
        q_k.append(_required(pt, f"{base}.self_attn.q_proj.weight").T.reshape(1152, 16, 72))
        q_b.append(_required(pt, f"{base}.self_attn.q_proj.bias").reshape(16, 72))
        v_k.append(_required(pt, f"{base}.self_attn.v_proj.weight").T.reshape(1152, 16, 72))
        v_b.append(_required(pt, f"{base}.self_attn.v_proj.bias").reshape(16, 72))
        o_k.append(_required(pt, f"{base}.self_attn.out_proj.weight").T.reshape(16, 72, 1152))
        o_b.append(_required(pt, f"{base}.self_attn.out_proj.bias"))

    _set(mapped, "PaliGemma/img/Transformer/encoderblock/LayerNorm_0/scale", _stack(ln0_scale))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/LayerNorm_0/bias", _stack(ln0_bias))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/LayerNorm_1/scale", _stack(ln1_scale))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/LayerNorm_1/bias", _stack(ln1_bias))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/kernel", _stack(d0k))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_0/bias", _stack(d0b))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_1/kernel", _stack(d1k))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MlpBlock_0/Dense_1/bias", _stack(d1b))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/key/kernel", _stack(k_k))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/key/bias", _stack(k_b))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/kernel", _stack(q_k))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/query/bias", _stack(q_b))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/value/kernel", _stack(v_k))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/value/bias", _stack(v_b))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/out/kernel", _stack(o_k))
    _set(mapped, "PaliGemma/img/Transformer/encoderblock/MultiHeadDotProductAttention_0/out/bias", _stack(o_b))


def _map_paligemma_llm(pt: dict[str, np.ndarray], mapped: dict[str, np.ndarray], num_layers: int = 18) -> None:
    prefix = "paligemma_with_expert.paligemma.model.language_model"
    if f"{prefix}.embed_tokens.weight" in pt:
        embed_tokens = pt[f"{prefix}.embed_tokens.weight"]
    elif "paligemma_with_expert.paligemma.lm_head.weight" in pt:
        # Tied weights may be saved only once by safetensors.
        embed_tokens = pt["paligemma_with_expert.paligemma.lm_head.weight"]
    else:
        raise KeyError("Missing PaliGemma embedding weights (embed_tokens/lm_head) in safetensors.")

    _set(mapped, "PaliGemma/llm/embedder/input_embedding", embed_tokens)
    _set(mapped, "PaliGemma/llm/final_norm/scale", _required(pt, f"{prefix}.norm.weight"))

    q_list, kv_list, o_list = [], [], []
    gate_list, up_list, down_list = [], [], []
    pre_attn_norm, pre_ffw_norm = [], []
    for i in range(num_layers):
        base = f"{prefix}.layers.{i}"
        q = _required(pt, f"{base}.self_attn.q_proj.weight").reshape(8, 256, 2048).transpose(0, 2, 1)
        k = _required(pt, f"{base}.self_attn.k_proj.weight").T
        v = _required(pt, f"{base}.self_attn.v_proj.weight").T
        o = _required(pt, f"{base}.self_attn.o_proj.weight").reshape(256, 8, 2048).transpose(1, 0, 2)
        q_list.append(q)
        kv_list.append(np.stack([k, v], axis=0)[:, None, ...])
        o_list.append(o)

        gate = _required(pt, f"{base}.mlp.gate_proj.weight").T
        up = _required(pt, f"{base}.mlp.up_proj.weight").T
        down = _required(pt, f"{base}.mlp.down_proj.weight").T
        gate_list.append(np.stack([gate, up], axis=0))
        down_list.append(down)

        pre_attn_norm.append(_required(pt, f"{base}.input_layernorm.weight"))
        pre_ffw_norm.append(_required(pt, f"{base}.post_attention_layernorm.weight"))

    _set(mapped, "PaliGemma/llm/layers/attn/q_einsum/w", _stack(q_list))
    _set(mapped, "PaliGemma/llm/layers/attn/kv_einsum/w", _stack(kv_list))
    _set(mapped, "PaliGemma/llm/layers/attn/attn_vec_einsum/w", _stack(o_list))
    _set(mapped, "PaliGemma/llm/layers/mlp/gating_einsum", _stack(gate_list))
    _set(mapped, "PaliGemma/llm/layers/mlp/linear", _stack(down_list))
    _set(mapped, "PaliGemma/llm/layers/pre_attention_norm/scale", _stack(pre_attn_norm))
    _set(mapped, "PaliGemma/llm/layers/pre_ffw_norm/scale", _stack(pre_ffw_norm))


def _map_expert_llm_pi05(pt: dict[str, np.ndarray], mapped: dict[str, np.ndarray], num_layers: int = 18) -> None:
    prefix = "paligemma_with_expert.gemma_expert.model"
    _set(mapped, "PaliGemma/llm/final_norm_1/Dense_0/bias", _required(pt, f"{prefix}.norm.dense.bias"))
    _set(mapped, "PaliGemma/llm/final_norm_1/Dense_0/kernel", _required(pt, f"{prefix}.norm.dense.weight").T)

    q_list, kv_list, o_list = [], [], []
    gate_list, down_list = [], []
    pre_attn_k, pre_attn_b, pre_ffw_k, pre_ffw_b = [], [], [], []
    for i in range(num_layers):
        base = f"{prefix}.layers.{i}"
        q = _required(pt, f"{base}.self_attn.q_proj.weight").reshape(8, 256, 1024).transpose(0, 2, 1)
        k = _required(pt, f"{base}.self_attn.k_proj.weight").T
        v = _required(pt, f"{base}.self_attn.v_proj.weight").T
        # torch shape: [1024, 2048], JAX expects [8,256,1024]
        o = _required(pt, f"{base}.self_attn.o_proj.weight").T.reshape(8, 256, 1024)
        q_list.append(q)
        kv_list.append(np.stack([k, v], axis=0)[:, None, ...])
        o_list.append(o)

        gate = _required(pt, f"{base}.mlp.gate_proj.weight").T
        up = _required(pt, f"{base}.mlp.up_proj.weight").T
        down = _required(pt, f"{base}.mlp.down_proj.weight").T
        gate_list.append(np.stack([gate, up], axis=0))
        down_list.append(down)

        pre_attn_k.append(_required(pt, f"{base}.input_layernorm.dense.weight").T)
        pre_attn_b.append(_required(pt, f"{base}.input_layernorm.dense.bias"))
        pre_ffw_k.append(_required(pt, f"{base}.post_attention_layernorm.dense.weight").T)
        pre_ffw_b.append(_required(pt, f"{base}.post_attention_layernorm.dense.bias"))

    _set(mapped, "PaliGemma/llm/layers/attn/q_einsum_1/w", _stack(q_list))
    _set(mapped, "PaliGemma/llm/layers/attn/kv_einsum_1/w", _stack(kv_list))
    _set(mapped, "PaliGemma/llm/layers/attn/attn_vec_einsum_1/w", _stack(o_list))
    _set(mapped, "PaliGemma/llm/layers/mlp_1/gating_einsum", _stack(gate_list))
    _set(mapped, "PaliGemma/llm/layers/mlp_1/linear", _stack(down_list))
    _set(mapped, "PaliGemma/llm/layers/pre_attention_norm_1/Dense_0/kernel", _stack(pre_attn_k))
    _set(mapped, "PaliGemma/llm/layers/pre_attention_norm_1/Dense_0/bias", _stack(pre_attn_b))
    _set(mapped, "PaliGemma/llm/layers/pre_ffw_norm_1/Dense_0/kernel", _stack(pre_ffw_k))
    _set(mapped, "PaliGemma/llm/layers/pre_ffw_norm_1/Dense_0/bias", _stack(pre_ffw_b))


@dataclasses.dataclass
class Args:
    safetensors_path: str
    output_dir: str
    config_name: str = "pi0_5_droid_ricl_low_mem"
    action_dim_override: int | None = None
    overwrite: bool = False
    strict_shapes: bool = True
    dry_run: bool = False


def main(args: Args) -> None:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    src = pathlib.Path(args.safetensors_path).expanduser().resolve()
    out_dir = pathlib.Path(args.output_dir).expanduser().resolve()
    out_params = out_dir / "params"
    if not src.exists():
        raise FileNotFoundError(f"safetensors file not found: {src}")
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory exists: {out_dir}. Use --overwrite.")
        import shutil

        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = _config.get_config(args.config_name)
    model_config = cfg.model
    if args.action_dim_override is not None:
        model_config = dataclasses.replace(model_config, action_dim=args.action_dim_override)
    model = model_config.create(jax.random.key(0))
    ref_params = nnx.state(model).to_pure_dict()
    flat_ref = traverse_util.flatten_dict(ref_params, sep="/")

    pt = _to_np_map(src)
    mapped: dict[str, np.ndarray] = {}
    _map_projection_params(pt, mapped)
    _map_vision_backbone(pt, mapped)
    _map_paligemma_llm(pt, mapped)
    _map_expert_llm_pi05(pt, mapped)

    flat_out = dict(flat_ref)
    replaced, missing_in_source, missing_in_target, shape_mismatch = 0, [], [], []
    for key, value in mapped.items():
        if key not in flat_ref:
            missing_in_target.append(key)
            continue
        if tuple(flat_ref[key].shape) != tuple(value.shape):
            shape_mismatch.append((key, tuple(value.shape), tuple(flat_ref[key].shape)))
            continue
        flat_out[key] = value.astype(np.asarray(flat_ref[key]).dtype, copy=False)
        replaced += 1

    if args.strict_shapes and shape_mismatch:
        mismatches = "\n".join([f"{k}: src{src_shape} != dst{dst_shape}" for k, src_shape, dst_shape in shape_mismatch[:30]])
        raise ValueError(
            "Shape mismatch while converting checkpoint. This usually means the safetensors checkpoint "
            "and target model config are architecturally incompatible.\n"
            f"First mismatches:\n{mismatches}"
        )

    if args.strict_shapes:
        for key in flat_ref:
            if key not in mapped:
                missing_in_source.append(key)

    if not args.dry_run:
        out_params_dict = traverse_util.unflatten_dict(flat_out, sep="/")
        with ocp.PyTreeCheckpointer() as ckptr:
            ckptr.save(str(out_params), ocp.args.PyTreeSave(item={"params": out_params_dict}))

    report: dict[str, Any] = {
        "safetensors_path": str(src),
        "config_name": args.config_name,
        "action_dim_override": args.action_dim_override,
        "output_params_dir": str(out_params),
        "dry_run": args.dry_run,
        "replaced_keys": replaced,
        "total_target_keys": len(flat_ref),
        "mapped_keys": len(mapped),
        "missing_in_source_count": len(missing_in_source),
        "missing_in_source_examples": missing_in_source[:20],
        "missing_in_target_count": len(missing_in_target),
        "missing_in_target_examples": missing_in_target[:20],
        "shape_mismatch_count": len(shape_mismatch),
        "shape_mismatch_examples": [
            {"key": k, "source_shape": src_shape, "target_shape": dst_shape}
            for (k, src_shape, dst_shape) in shape_mismatch[:20]
        ],
    }
    (out_dir / "conversion_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))
