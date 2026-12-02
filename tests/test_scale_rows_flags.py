"""The Flux role table names every block Linear under every layout ComfyUI's detection builds.

ComfyUI builds its Flux class from flags its detection reads off the header
(comfy/model_detection.py): ``yak_mlp`` where the header holds a gated MLP
(``double_blocks.0.img_mlp.gate_proj.weight``, Ovis), ``txt_norm``,
``global_modulation`` and ``mlp_silu_act`` (FLUX.2's layout). The pack's
flux adapters bind that class whatever the flags, and under the shared NVFP4
activation scale a block Linear their table does not know refuses
(adapters/scale_rows.py). So the table must know every path every flag set
builds. Each case builds stock Flux at toy size on real ComfyUI and walks
its block Linears against ``FLUX_SCALE_ROLES``; the comfy-canary job runs it
against comfy master and the newest release.
"""
from __future__ import annotations

import pytest
import torch

from pad_rows_comfy_helpers import assert_every_block_linear_named, real_comfy

# Each flag on its own, Ovis's pair, FLUX.2's layout, and all four together.
FLAG_SETS = {
    "detected defaults": {},
    "yak_mlp": {"yak_mlp": True},
    "mlp_silu_act": {"mlp_silu_act": True},
    "global_modulation": {"global_modulation": True},
    "txt_norm": {"txt_norm": True},
    "ovis": {"yak_mlp": True, "txt_norm": True, "txt_ids_dims": [1, 2]},
    "flux2": {"global_modulation": True, "mlp_silu_act": True, "qkv_bias": False,
              "ops_bias": False, "txt_ids_dims": [3]},
    "every flag": {"yak_mlp": True, "mlp_silu_act": True, "global_modulation": True,
                   "txt_norm": True},
}


@pytest.mark.parametrize("name", sorted(FLAG_SETS))
def test_every_flux_layout_names_each_block_linear(name):
    from dgx_monarch.adapters.flux_family import FLUX_SCALE_ROLES

    with real_comfy("scale-rows-flags", "comfy.ldm.flux.model") as (ops, flux_model):
        kwargs = {"in_channels": 16, "out_channels": 16, "vec_in_dim": None,
                  "context_in_dim": 64, "hidden_size": 256, "mlp_ratio": 4.0, "num_heads": 2,
                  "depth": 2, "depth_single_blocks": 2, "axes_dim": [16, 56, 56], "theta": 10000,
                  "patch_size": 2, "qkv_bias": True, "guidance_embed": False, "txt_ids_dims": [],
                  "dtype": torch.float32, "device": "meta",
                  "operations": ops.disable_weight_init}
        kwargs.update(FLAG_SETS[name])
        try:
            model = flux_model.Flux(**kwargs)
        except TypeError as exc:  # detection sets the flag and the class parted with it
            pytest.fail(f"this ComfyUI's Flux no longer takes the {name} flag: {exc}")
        assert_every_block_linear_named(model, FLUX_SCALE_ROLES)
        if name in ("yak_mlp", "ovis", "every flag"):  # the gated MLP is what it builds
            paths = {path for path, _module in model.named_modules()}
            assert "double_blocks.0.img_mlp.gate_proj" in paths
