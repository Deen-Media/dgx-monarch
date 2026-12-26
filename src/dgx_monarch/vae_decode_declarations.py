"""Hashes of individually reviewed stock functions used by the decoder census."""

from __future__ import annotations

import builtins
import functools
import struct
import sys
import types
from enum import Enum, EnumType, Flag, IntEnum, IntFlag, ReprEnum, StrEnum
from typing import Any

from .vae_decode_instructions import instructions_of

# SHA-256 of each reviewed declaration after dedent, including
# internal blank lines and the final newline. No other source is compiled.
# A new implementation loses the exception until its purpose is reviewed.
# A declaration may have the same class and method name in multiple families.
# The unit check pins each such definition to its own module.
WAN = {
    "WanVAE.decode": "41b963ff8a39900523781576efebb7f80297d836d22fe1bda5cc140617cfd5f7",
    "count_cache_layers": "74848173752121fea6a6ac53aa391df237e9f6f68feb37f794d2bcc8432ed74e",
    "Decoder3d.forward": "b9a956b662f0cbf65b799b913e7f5c54a97efa9950982be2a5b6f96c0b296bff",
    "Decoder3d.run_up": "eb1d05b82cfdc2c9589842011b3328bedaa2ede38dff2b9ab3ba65258f0e14a5",
    "CausalConv3d.forward": "932c483f696c498ab831d8a7fb408d24621737d0364a401496d8bcf8bda1badd",
    "RMS_norm.forward": "f92cbba654ecc9c659358078c17840e9a504e9aa0d3eb879e9b6bc9f8e28efe9",
    "Resample.forward": "5b6d408877d5450bcefbe44e275d568fa9577e536bc71baec5c9827cfd4f327e",
    "ResidualBlock.forward": "b46abd0a1566b6b5a7bec3c332cd324ed5b90dff5175d4682d91c2163fc39e38",
    "AttentionBlock.forward": "ab463e3a7b9e59f2f303cdae71297fc55b42a301862b842f2d6a40adbf091751",
}
H3 = {
    "MiniMaxH3VideoVAE.decode_temporal": "9ca4d63079a186e5a74e25fb6ae072c4ed1845b4dde29ca3f1c11c355045e2af",
    "MiniMaxH3VideoVAE._adaptive_decode": "a0a515bb5e7c6652cfe6f385eb5e2e6cd14b658371414df1f2e13f30ab627de5",
    "MiniMaxH3VideoVAE._decode_pixels": "743255cb590f525f7bb4d94ff5a009725e542e0ded4eed68710b8cdf84fea689",
}
# These are only available to the separate tiled binding check. A
# declaration alone does not authorize a new consumer in reviewed_use.
TILED = {
    "comfy.sd.VAE.decode_tiled": {
        "2f44247ca90c79532411817e37e8a4b780155ac704e067dc92b2e3e346c4226c",
        "4b82860cff23fa3a2ca44200da6981ed086f0da0787d3a1e742ed4d261c469b0",
    },
    "comfy.sd.VAE.decode_tiled_3d": {"2d1fac52902aa8caa957a7bbde834d32df57a4db2f7677e5725b5fe2f8c2d29f"},
    "comfy.utils.tiled_scale_multidim": {"7c25f6cdfb945974faf66d076d297d6b271eaa13bf7274ccf5439f8c777415a5"},
}
DECLARATIONS = {
    # Wan's convolutions, including the one-frame causal autopadding path.
    # The two uncast variants release offload state in ops or model_management.
    "comfy.ops.run_every_op": {"21ab129a22bd7d481fff6aa1c0cc38aa0589881ed9072cde1bc66f9298b96285"},
    "comfy.ops.disable_weight_init.Conv2d.forward": {"cf814e4ed8337c10997bf856139dbbb08007d8e4cc7027aceb56348643d06960"},
    "comfy.ops.disable_weight_init.Conv2d.forward_comfy_cast_weights": {"54a1a170993c0d39ed69a32988eb3547d2ffacae773ac6e4bd045be418393879"},
    "comfy.ops.disable_weight_init.Conv3d.forward": {"ed42530e1447fb25a332aad1b46c60f4c96d32b56ef01c3ddc9a3e6c44732a80"},
    "comfy.ops.disable_weight_init.Conv3d._conv_forward": {
        "555686d5f98a8f4b020ed4ca3960c69464c97010908222017fbd96df5ccbd8ef",
        "757b6f6adf68be1349bd8130de03fbf46e91560a376f80b4016f725eda55a311",
    },
    "comfy.ops.disable_weight_init.Conv3d.forward_comfy_cast_weights": {"e3be43cf49e795dc0403f71cd02323bce03c40779a8a4b96ddf94ecb07df6e1d"},
    "comfy.ops.CastBiasWeightContext.__init__": {"9c77ccbc946b1aeeac2ef52f6904340de898fc18b053f4279750deced5b64a8d"},
    "comfy.ops.CastBiasWeightContext.__enter__": {"77955920ac5d416c3c203b00de84fb4d516b34a82a56ac1de7cb72565d84fab0"},
    "comfy.ops.CastBiasWeightContext.__exit__": {"c4388af705f99315976da4fcc0bcb47c9e4411f6ac5e9f6844128926fd9b1665"},
    "comfy.ops.cast_bias_weight": {
        "929cf1670c50684858cc6395f02bc6cb898c41b08785137d0abe1cdde2e1cf2f",
        "c660a8b1717073fedd9af3f809a3f30db30ab22e1dfa1ed44024ce644d0d92b7",
    },
    "comfy.ops.cast_modules_with_vbar": {
        "a14dc4606cd12fb2698e0f31a39a43d47e85c75e3075c91a5925e06eafb41bcc",
        "36152eb081fe2e674fb0455a2647901384fe5d6fec7b619ffde8cefbbe01e581",
    },
    "comfy.ops.resolve_cast_module_with_vbar": {
        "e2bf158c9b4732389f44a6f867f53a9796a5dc02d97ac1e7e937349b5a33d4c3",
        "0ddd3f91ab8caa024870c1ad0c6f0ba922863631c6c9967fb4dc89cbd0af31e1",
    },
    "comfy.ops.CombinedLinear.prepare": {"f97668da7bdb2469b63d83a87c12773c67ce1a1262a614dc9910463cd9f40636"},
    "comfy.model_management.new_stream": {"fbbbdadea0e07f76bdd6594d650d33bf48e7754447afce61a47dac7625595aea"},
    "comfy.memory_management.read_tensor_file_slice_into": {
        "d55ad71d6d51c18cbf3f6899a934c0d24bfe0b0f278e14f4d264f5cf006953ad",
    },
    "comfy.memory_management.vram_aligned_size": {"127ea51551204b60d5ccbf35b7a48bfaa8f480cd36243cf87ea22b1d03bb2336"},
    "comfy.memory_management.interpret_gathered_like": {
        "3a60f810ea31d595cc2964144495651cc5cee65bab6c5e7083fa7272849115c8",
    },
    "comfy.memory_management.cat_gathered": {"43760507aaf67d7f0fca24b494dceee61191f6be564c91c6ddd64c582177f25c"},
    "comfy.ldm.util.get_obj_from_str": {"944503d9cb9ef37c8c2e8a6fb3dc762157a6d839f9752a9eef34d4de21914f6a"},
    "comfy.ldm.util.instantiate_from_config": {"f997c6baa4655cf7d5854362b608d97453c550acf33a8c959daf49933b778730"},
    "comfy.ldm.models.autoencoder.AbstractAutoencoder.instantiate_optimizer_from_config": {
        "f5afbc1bbb33c08572af0a60fbd532ec3212099a85958927f12dc30d63e800cc",
    },
    "comfy.ldm.models.autoencoder.AutoencodingEngine.__init__": {
        "8a89540d004a13097c19173c9d73665134bf9becaabf4773b3eb4b3f97de3048",
    },
    "comfy.ldm.minimax.vae.CausalConv3d.forward": {"503cb98c703085e6d5ff6adbc9b032c90ffee7c7259cce6bfccae4e01bc5951c"},
    "comfy.ldm.minimax.vae._kitchen_ndhwc": {"c5783535c1bbdbbf5eec1ccd255d9dbd3da02df19540b9b9ba6a07296d6a7fd4"},
    "comfy.ldm.modules.diffusionmodules.model.fused_norm_served": {
        "1ea77761cbbac3f5c162118cc06d80a2bdc92cab97921af789ddf20d1c699eb7",
    },
    "comfy.ldm.modules.attention.AttentionTensorContainer.take": {
        "472371f2c53f3ec1c8537a2fd7fd24351f8fb242f2552eabf6bee8ce4e2b8f28",
    },
    "comfy.ldm.modules.ema.LitEma.forward": {"5419e39c77c747416973f399408f48a67dfc49f3d18a2eba6cc07db4db6dba66"},
    "comfy.ldm.modules.ema.LitEma.reset_num_updates": {
        "115838a02ffc20a8cf79a8df5fc00961af49c54eb03c37320721bb5a3d49b649",
    },
    "comfy.ldm.modules.ema.LitEma.store": {"47f24f7542f3c6be17a898b047480d8fdf31b652c2be2c6c77b5b0d4bf436daf"},
    "comfy.ops.uncast_bias_weight": {
        "31fed5cc6ff1675b653f591e47d440d19888f70039e69b1db5579f6ec1de572d",
        "e9873f120bbc9f054e31c7a37b14a3757e57ab3a8d4f07dbcd9252cb02af5330",
    },
    "comfy.model_management.cast_to": {"9c3e13f54c482641ed6feadb69e8bb09c2ee5a486a02e7f75f018e98ec4c8e42"},
    "comfy.model_management.sync_stream": {"0045aeb5bee59e9926425f3eae2d24d972531fcd16a27b607d628f11c01ceb7a"},
    "comfy.model_management.device_supports_non_blocking": {
        "65931db9791a69dc694755d7aa069a14a281a3433902cccb6600be84925d4c0f",
        "c188748e9619a12bfa1f6ad8f1da121d3b09a792dd702306e1390fc915e94857",
    },
    "comfy.model_management.intermediate_dtype": {"3dc29c893b30d810847d84e2b45a4bd38226237e6106a87edd12f78b8d9609f8"},
    "comfy.sd.VAE.vae_output_dtype": {"6deb476972f09b9d581e6cad19de5928c3db88ee4fd140a30f8de6c85407d812"},
    "comfy.model_management.uncast_weights": {"2d0e027103a282b8b9dec4eaa2b84ff67f8619461e32449b69c7a90123dc2eae"},
    "comfy.model_management.cleanup_cast_module": {"37c83e74d852b1ef9b24e1f94c9d98b01d611a86acf3bd8545fd47128752ea8c"},
    "comfy.model_management.get_cast_buffer": {"4dda1dcedf3bd5351515475e5f7471b094e4fb6efe066faffbd73279532aaf61"},
    "comfy.model_management.get_aimdo_cast_buffer": {"a16abbc7403e009230c7e5c81ca340b66d2b318ea3dc54da9f0a20f651660296"},
    "comfy.model_management.mark_mmap_dirty": {"24c46cb36cfc8cd336b4c8f0be63a85a8252727fa6f9c72dcdb9ad316e975c27"},
    "comfy.model_management.pin_eviction_tiers": {"8dea8fcd646230af33a723b095d081442db50e07e7ca9be323f14737503ab582"},
    "comfy.model_management.registration_eviction_tiers": {"b42746b72b7824f0235071df938def17ea985116f394e934984222afd4aadd48"},
    "comfy.model_management.sync_all_offload_streams": {"a9058f6296ed6bb9eeafa880b05f50cc35774763e1a277d9b2acc1b68d856bf3"},
    "comfy.ops.MixedPrecisionOp.can_use_quantized_matmul": {"2e5bf07a45552decc0317c0304268ce0309c839e9c148eac635a99087647508a"},
    "comfy.ops._eager_input_act": {"d5d7afb2100a62d3502e7d503ea96b9b6149f3959481385303d07d657355a326"},
    # Stock decoder constructors whose table reads configure already-built modules.
    "comfy.ldm.lightricks.vae.na_diffusion_decoder.CausalDiffusionVAE.__init__": {
        "004685b4e489fac9dab4e368baed0a3494f067519da1e7cb6cab455c114f6a3d",
    },
    "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.__init__": {
        "bd8d7d593b92c5d2079d15b17274cbabaaefa407d3de6a3f487155f86fc7edaa",
    },
    "comfy.ops.CombinedLinear.__init__": {"84d24e875231686c2621563411e9c6c6ac55b66e34dac554cd545b4e204fdd1f"},
    "comfy.ldm.minimax.vae.EncoderFCN3D.__init__": {"9e2ea6e07338b0146b8d4b50845700d4625bac93544e3562fe892d538d052cbd"},
    # Release dependencies. Matching these does not authorize a stream or VBAR transfer.
    "comfy_aimdo.model_vbar.vbar_unpin": {"e9f73c2a374de624da14e3dce28f2d88ab779da5ee1c47600daecc2f58712384"},
    "comfy.model_management.current_stream": {"379df824c4e0f21a9191a4fecc14b07e9bd9da61b6eff0efca2f1e0bdd60778b"},
    "comfy.model_management.get_offload_stream": {"b5b83cc071532376b6f7596839899d0aa9d2eb8892d4d3b4b78805781db9e3b6"},
    "comfy.model_management.is_device_cpu": {"5c946378941e600d46832edf0ef546160231b361213edf083863d6673e14f60b"},
    "comfy.model_management.is_device_cuda": {"77b68135fb3bb78d8966228de75702a6a4cce7f37944ceefa6176817ad20c653"},
    "comfy.model_management.is_device_xpu": {"b9dd32701d345e627c9e349b335b5e90a7944aa918403aeaec29a083d0bc3ef3"},
    "comfy.model_management.is_device_npu": {"50d24cf5265668a7a6080aaf43e8b30aaa21f5a8906edd307ec48c68e0113f3e"},
    "comfy.model_management.is_intel_xpu": {"9e2dc2dbf77436e73f32b8ac3b862383453275b118b85ab6644b4d05b789bd9f"},
    "comfy.model_management.is_device_type": {"921a55b5885ef7f61bd8d316d6f2106d8609d0189469bef89a4c5aeaa1aa62e1"},
    "comfy.model_management.is_device_mps": {"50dfbb5c5737b5ce52865c3b5be3d07a62d1997d6cbf176a4a6cb50e1d3c1d58"},
    **{"comfy.ldm.wan.vae." + name: {value} for name, value in WAN.items()},
    **{"comfy.ldm.minimax.vae." + name: {value} for name, value in H3.items()},
    "comfy.sd.VAE.decode_tiled": {
        "2f44247ca90c79532411817e37e8a4b780155ac704e067dc92b2e3e346c4226c",
        "4b82860cff23fa3a2ca44200da6981ed086f0da0787d3a1e742ed4d261c469b0",
    },
    "comfy.sd.VAE.decode_tiled_3d": {"2d1fac52902aa8caa957a7bbde834d32df57a4db2f7677e5725b5fe2f8c2d29f"},
    "comfy.ldm.modules.diffusionmodules.model.torch_cat_if_needed": {
        "4b3fd58b5704f3e2f0b75ce3d2ace9343023c62c5a21759be88506f27f7a52a5",
    },
    "comfy.ops.materialize_meta_param": {"e566459f01caed4e839fc507dc5830ad9775af6deeb292e0f02f201885debb07"},
    "disable_weight_init._zero_init_parameter": {"21e958faa956cc4a10a8e544ae755dbd4bf4fb302675a9b6b5d51669ccbc6bf2"},
    "disable_weight_init._lazy_load_from_state_dict": {
        "e36a36868254d665cdf3e847d9176a202268dcca8495e8ef60019dc17b693dfb",
    },
    "disable_weight_init.RMSNorm.reset_parameters": {"0f8ef5435d8129c2c6c58255dcb281eb0d7ac7545c9926d9bf477faf43b844b1"},
    "disable_weight_init.Embedding.reset_parameters": {"0f8ef5435d8129c2c6c58255dcb281eb0d7ac7545c9926d9bf477faf43b844b1"},
    "disable_weight_init.Linear.__init__": {"5eb3ec0e5aa40595c7dcc2bf9316fa1578d1577cddee0744e2b0cff0d18b4a79"},
    "disable_weight_init.Linear._load_from_state_dict": {"5be553ef7bf96b686029614029521202d692494a1518c62841a4caeb60d6a234"},
    "disable_weight_init.Embedding.__init__": {"f4661b8e2382a333c281577fd8b5a41eff9069357a1fdb286e617b50efb991db"},
    "disable_weight_init.Embedding._load_from_state_dict": {"5909a717265c0de14152a17d8fc8c07fd224dbb8a78c5e7656281769af04c90e"},
    "comfy.memory_management.extra_ram_release": {"ffecacaf56a8d58d633b27887d93ddb65364d782ae98e4a9699a2afbaeb5ef10"},
    "CausalConv3d.forward": {"bb11daa0e078a1de28a5a2afe596e010148e7abb549b374d3e4e2b01b95cb857"},
    "VideoVAE.decode": {"49df83e31de51b8d00c041d1c7337a5865fb1a691e725697e2b5c8272dddb8e0"},
    "Encoder.forward": {"3a6ed5bdea107f1fb9549c53b2b3daef6763eec86623858037a79d4664071e8c"},
    "Decoder.forward": {"b55d4ba09bdf32eb8ef2a6ce04fd03b55e879817536d2689a86eec921a8091b1"},
    "DepthToSpaceUpsample.forward": {"bf8391f06e61da65c597b093b43c02298e969627fadd050f17259f3635d16d33"},
    "ResnetBlock3D.forward": {"0eebacc8cbe404be743092883b77333ac60676bbeaab07fef55ac61af838bc01"},
    "SpaceToDepthDownsample.forward": {"57d3a714decc5b3786edd6958e23ad05714afb8ac2c66c2f3d4c8c098d7937d3"},
    "mark_conv3d_ended": {"55b1ec102140c4dd0ff000013b369797523f0b2eb45fc621258411d22d361935"},
    "CausalDiffusionVAE.decode": {"80f1c76e2ee0f4f61b34ab47e1795e64f6d49011650eb567936be3fbf19227bb"},
    "pin_memory": {"24275c9e90a92ea5b874ed361b870bcd43201a26cca09fdce7ff7c45a450c2b6"},
    "comfy.pinned_memory.get_pin": {"8620d6e1bb37fa309c7f2b40ad14d41632cc6ce87f1b0ea4de1467730e86b4be"},
    "Resample.forward": {
        WAN["Resample.forward"],
        "fce1dfd79546ae55ccadf15c0e82ac2dbcdc8e493830ab684057d48b852c7570",
    },
    "ResidualBlock.forward": {
        WAN["ResidualBlock.forward"],
        "f40bc8ee28a8cd2240cf53e2ee1c2dbeb468fe3d391031ae84390f24662efc08",
    },
    "Decoder3d.forward": {
        WAN["Decoder3d.forward"],
        "d344c6e5c9caaca19f7a714804a4fc0226e20746f8d4c7a721892c16cee938c9",
    },
    "Encoder3d.forward": {
        "64cfb90f3516118c5b00bf83bd1e598041de1d4ecc2bcc1a0b2668121b76f5a9",
        "cee43fad46b8e3bd5970b5b533a988528d41cf463b611151188330fd456568bc",
    },
    "WanVAE.decode": {
        WAN["WanVAE.decode"],
        "c48099040e9a2f575e6212fec1c8444c50337a0429563d0270dbbff9881952c9",
    },
    "Decoder3d.run_up": {WAN["Decoder3d.run_up"]},
    "Up_ResidualBlock.forward": {"6e14a38a0a99bf1631cd83a47ee2a6bfa494e213059f95676db40d9c1e0acbeb"},
    "Down_ResidualBlock.forward": {"95116b7712d948e1c4dc8a33a08e0613e45a5865f4491cdf77bcad4859f7ed96"},
    "DiagonalGaussianDistribution.nll": {"46b41b6b9b7ab827fc28d44ebf7e8599073708d402416639ef2c6fc1c4733b1b"},
    "get_total_memory": {
        "c41312b1cb06c613d800d883e3564bcac7b595ad490acf8379711d1d907e5881",
        "87c3c96fa54bde47cc3748d7033c70966c4220418dc298af165e5842782e5df9",
    },
    "get_free_memory": {
        "6920b77a2db7bcd8e33e04093d360a212abac730671142b79cd3ada14630e4de",
        "8430b89ae74776ede5c330bbe19349dc9d07c0cb6446d78cd565882dec221182",
    },
    "ensure_pin_budget": {"9f6b9bd0639c554eab4f202718642e2e95e09a886671ca2a2f3bab47ab5e3c2a"},
    "ensure_pin_registerable": {"c57fd3243e1ef2f76544cd6559b9fb1cf2295b20cd798d2a063700e20eac6989"},
    "free_registrations": {"cd259257fb989462f93a22088d0af1b9c552d147f49c3f0ff12f0342edc8d192"},
    "free_model_pins": {"ca629eb423584babd0d1e6a581262f3ed43482d9781086c12454b83a61c30398"},
    "HostWriter.__init__": {"b113d43c44eed50db5f221ba75ea4d5b26dce37652b0e568513791280c0a5ad0"},
    "attention_sub_quad": {"99070ce0c451460a16f84019a2854e24342b834f28bc21390b6a1e6446dd3edf"},
    "attention_split": {"c31ab58c4c355d9ec5744881e6ada7599ae6d86570daf6ae683e60f9dc01ce2a"},
    "slice_attention": {"45e4597dbddb9d4a4eb5b35953ab6ea502251d16b2d6c2f7fab2d8ed873239f3"},
    "MiniMaxH3VideoVAE._decode_tile_row": {
        "fb1d3e5609cba012efeb9d21f50c62e90297d1c4d84492c10a4e5ec916252307",
        "5d9e0ecbaabf15bea524fb95991e855ad0974016235df9cbbbcc7bd345b814ba",
    },
    "get_max_chunk_size": {"3794d5a231c40c83bbb075022cd329c23c17be25d3bd480c7dc8c1ceb6ee33a3"},
    "_limited": {"abc59c2086db5a36a717136a6088cdd8648de3513221d9ddc8fe4f7a80578536"},
    "virtual_memory_total": {"5c2c6b97e3cd77873a8159fbf6839089e98b0465b6d72ba21e47719ae0399817"},
    "virtual_memory_available": {"dcfad4f2069a23532a68eec859e0dfd92a8de0179ed99f83ed4c663e7e227d4f"},
    "VAE.decode": {
        "c3c5a70ec025694ce01287ad0da77713bc75a21aa436b8d530f7f364e50697ae",
        "df35c58d99d89f2c00dfff147918387a748628276f4d5433bcf3feeb57f4fcc8",
    },
    "_own_cgroup_dirs": {"69796fa6b6b465c955db1906a1474ecada3aa1315f5a9d9241be6f9b585c8ff2"},
    "_cgroup_directories": {"e588b61357024e8faaeda5d1f098d81da6dea5f311d5f9a2200e74accd8b400d"},
    "models_for_pin_eviction": {
        "b73fb543cc25ec9b31f8fe7936cabf56d568d7dccf73aac29dc2066e823265c3",
        "ff0d1e9bb138bf658e82d2a3bddff4e202943a4824ab2d5965943ca21f48ed2b",
    },
    "reset_cast_buffers": {
        "1e3ab7e0e66433e72677b6bd805004bfb0048ce91fb8e7d210cfe4ed8593f7cb",
        "3e8b0d88933617dfa590403fdeef187a34a2f1c81c5cbe2bf42b49be3f4256d9",
    },
    "interrupt_current_processing": {"41192e21d197d144587b2e6f5e58a8c4cd3cf05d36470a2902040301e0cfb48a"},
    "processing_interrupted": {"995b0e652c726b6938ff3ccc698d4c8fc0061922d36d731e0375211de9631bf0"},
    "throw_exception_if_processing_interrupted": {"a5df93cdbc0074a28be74f6d79f9936ab38242d2dceca51aa130117fefc6c04d"},
}

_STDLIB_ENUMS = (Enum, IntEnum, StrEnum, Flag, IntFlag, ReprEnum)
_ENUM_INTERNAL = frozenset({"_name_", "_value_", "__objclass__", "_sort_order_", "_all_values"})
_ENUM_SKIP = frozenset({
    "__dict__", "__weakref__", "__doc__", "__module__", "__qualname__", "__firstlineno__", "__static_attributes__",
    "_member_type_", "_use_args_", "_new_member_", "_generate_next_value_", "_value_repr_",
})


def _is_plain_enum(v: Any) -> bool:
    t = type(v)
    return t is bool or t is int or t is float or t is str or t is bytes or t is type(None)


def _valid_enum_bookkeeping(k: str, v: Any, cls: type) -> bool:
    if k == "_member_names_":
        return type(v) is list and all(type(x) is str for x in v)
    if k == "_hashable_values_":
        return type(v) is list and all(_is_plain_enum(x) for x in v)
    if k in ("_unhashable_values_", "_unhashable_values_map_"):
        return (type(v) is (list if k == "_unhashable_values_" else dict)) and not v
    return ((k == "_member_map_" and type(v) is dict and all(type(mk) is str and type(mv) is cls for mk, mv in v.items()))
            or (k == "_value2member_map_" and type(v) is dict and all(_is_plain_enum(mk) and type(mv) is cls for mk, mv in v.items())))


_ENUM_BOOKKEEPING = frozenset({"_member_names_", "_hashable_values_", "_unhashable_values_", "_unhashable_values_map_", "_member_map_", "_value2member_map_"})


def enum_descriptor_items(val: Any) -> tuple[Any, ...]:
    """Extract callables or values from an Enum class attribute without invoking descriptors."""
    t = type(val)
    return (tuple(a for a in (val.fget, val.fset, val.fdel) if a is not None) if t is property
            else (val.func,) if t is functools.cached_property
            else (val.__func__,) if (t is staticmethod or t is classmethod) else (val,))


def enum_descriptor_digest(val: Any, fmt: Any) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Format an Enum class attribute preserving descriptor kind and accessor positions."""
    t = type(val)
    if t is property:
        return ("property", tuple((k, "-" if a is None else fmt(a)) for k, a in (("fget", val.fget), ("fset", val.fset), ("fdel", val.fdel))))
    if t is functools.cached_property:
        return ("cached_property", (("func", fmt(val.func)),))
    return (t.__name__, (("func", fmt(val.__func__)),)) if (t is staticmethod or t is classmethod) else ("value", (("val", fmt(val)),))


def _has_mutable_container(val: Any, depth: int = 0) -> bool:
    t = type(val)
    if depth > 8 or t is list or t is dict or t is set or t is frozenset or t is bytearray:
        return True
    return t is tuple and any(_has_mutable_container(item, depth + 1) for item in val)


def safe_enum_state(val: Any, cls: type) -> tuple[str, Any, dict[str, Any], list[tuple[str, Any]]] | None:
    """Inspect a non-callable Enum member without invoking descriptors or foreign __dict__ properties."""
    if type(cls) is not EnumType or type(val) is not cls or callable(val):
        return None
    mro = vars(type)["__mro__"].__get__(cls)
    if not any(b is Enum for b in mro):
        return None
    dict_desc: Any = None
    extras_cls: list[tuple[str, Any]] = []
    for base in mro:
        bdict = vars(type)["__dict__"].__get__(base)
        if any(base is b for b in (object, int, str, float, bytes, *_STDLIB_ENUMS)):
            if dict_desc is None and type(desc := bdict.get("__dict__")) is types.GetSetDescriptorType and getattr(desc, "__objclass__", None) is base:
                dict_desc = desc
            continue
        if any(type(k) is not str for k in bdict) or any(
            k in bdict for k in ("__getattribute__", "__getattr__", "__setattr__", "__delattr__", "__slots__")
        ):
            return None
        if "__dict__" in bdict:
            desc = bdict["__dict__"]
            if type(desc) is not types.GetSetDescriptorType or getattr(desc, "__objclass__", None) is not base:
                return None
            dict_desc = dict_desc or desc
        for k, v in sorted(bdict.items()):
            vt = type(v)
            if k in _ENUM_SKIP or vt is cls or (k == "__new__" and v is Enum.__new__):
                continue
            if k in _ENUM_BOOKKEEPING:
                if not _valid_enum_bookkeeping(k, v, cls):
                    return None
                continue
            if vt is types.WrapperDescriptorType and v.__objclass__ is base and v.__name__ == k:
                continue
            if vt is types.MemberDescriptorType:
                return None
            if vt is types.MethodDescriptorType or vt is types.GetSetDescriptorType:
                continue
            if any(_has_mutable_container(item) for item in enum_descriptor_items(v)):
                return None
            extras_cls.append((k, v))
    if dict_desc is None:
        return None
    own = dict_desc.__get__(val, cls)
    if (type(own) is not dict or any(type(k) is not str for k in own)
            or type(own.get("_name_")) is not str or not _is_plain_enum(own.get("_value_"))):
        return None
    extra_inst = {k: v for k, v in sorted(own.items()) if k not in _ENUM_INTERNAL}
    if any(_has_mutable_container(v) for v in extra_inst.values()):
        return None
    return own["_name_"], own["_value_"], extra_inst, extras_cls


def safe_enum_class(cls: type) -> list[tuple[str, Any, dict[str, Any], list[tuple[str, Any]]]] | None:
    """Inspect an Enum class and every member, declaration order, alias, membership, and value mapping safely."""
    if type(cls) is not EnumType:
        return None
    cdict = vars(type)["__dict__"].__get__(cls)
    if any(type(k) is not str for k in cdict):
        return None
    members, v2m, mnames, hvals = (cdict.get("_member_map_"), cdict.get("_value2member_map_"),
                                   cdict.get("_member_names_"), cdict.get("_hashable_values_"))
    if (not _valid_enum_bookkeeping("_member_map_", members, cls) or not members
            or not _valid_enum_bookkeeping("_member_names_", mnames, cls)
            or (v2m is not None and not _valid_enum_bookkeeping("_value2member_map_", v2m, cls))
            or ("_hashable_values_" in cdict and not _valid_enum_bookkeeping("_hashable_values_", hvals, cls))):
        return None
    seen = (*members.values(), *(v2m or {}).values(), *(v for v in cdict.values() if type(v) is cls))
    cache: dict[int, tuple[str, Any, dict[str, Any], list[tuple[str, Any]]]] = {}
    for m in seen:
        if id(m) not in cache:
            if (st := safe_enum_state(m, cls)) is None:
                return None
            cache[id(m)] = st
    is_flag = any(b is Flag for b in vars(type)["__mro__"].__get__(cls))
    check_canon = (*members.values(), *(v for v in cdict.values() if type(v) is cls), *(() if is_flag else (v2m or {}).values()))
    if (len(set(mnames)) != len(mnames) or any(k not in members or cache[id(members[k])][0] != k for k in mnames)
            or any(cdict.get(k) is not m for k, m in members.items())
            or any(members.get(cache[id(m)][0]) is not m for m in check_canon)):
        return None
    expected = {k for k, m in members.items() if cache[id(m)][0] == k and (
        not is_flag or (type(cache[id(m)][1]) is int and cache[id(m)][1] > 0 and (cache[id(m)][1] & (cache[id(m)][1] - 1)) == 0))}
    if (not is_flag and not mnames) or set(mnames) != expected:
        return None
    h_entries: list[tuple[str, Any, dict[str, Any], list[tuple[str, Any]]]] = (
        [("hval:absent", None, {}, [])] if "_hashable_values_" not in cdict else
        [("hval:present", len(hvals), {}, []), *((f"hval:{i}", x, {}, []) for i, x in enumerate(hvals))])
    _vk = lambda k: struct.pack(">d", k).hex() if type(k) is float else repr(k)  # noqa: E731
    return [
        *((f"member:{i}:{k}->{cache[id(m)][0]}", *cache[id(m)][1:]) for i, (k, m) in enumerate(members.items())),
        *((f"order:{i}:{k}->{cache[id(members[k])][0]}", *cache[id(members[k])][1:]) for i, k in enumerate(mnames)),
        *((f"attr:{k}->{cache[id(v)][0]}", *cache[id(v)][1:]) for k, v in sorted(cdict.items()) if type(v) is cls and k not in members),
        *((f"val:{type(k).__name__}:{_vk(k)}->{cache[id(m)][0]}", *cache[id(m)][1:])
          for k, m in sorted((v2m or {}).items(), key=lambda kv: (type(kv[0]).__name__, _vk(kv[0])))),
        *h_entries,
    ]


def only_isinstance_ref(fn: types.FunctionType, cls: type) -> bool:
    """True when every bytecode reference to ``cls`` inside ``fn`` is solely the 2nd arg of builtin ``isinstance``."""
    ns = fn.__globals__
    if type(ns) is not dict or "isinstance" in ns or fn.__builtins__ is not vars(builtins):
        return False
    if not (names := {k for k, v in ns.items() if v is cls}):
        return False
    seen, stack = False, [fn.__code__]
    while stack:
        code = stack.pop()
        stack.extend(c for c in code.co_consts if type(c) is types.CodeType)
        if not names.intersection(code.co_names):
            continue
        ops = [op for op in instructions_of(code) if op.opname not in ("CACHE", "NOP", "EXTENDED_ARG", "PRECALL")]
        for i, op in enumerate(ops):
            if op.argval not in names or op.opname == "LOAD_CONST":
                continue
            seen = True
            if (op.opname not in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS")
                    or i < 2 or i + 1 >= len(ops) or ops[i + 1].opname != "CALL" or ops[i + 1].arg != 2):
                return False
            k = i - 1
            while k > 0 and ops[k].opname == "LOAD_ATTR" and i - k <= 4:
                k -= 1
            if (k < 1 or ops[k].opname not in ("LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK")
                    or ops[k - 1].opname not in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS")
                    or ops[k - 1].argval != "isinstance" or any(o.is_jump_target for o in ops[k:i + 2])):
                return False
    return seen


_NATIVE_CALLABLES = (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodDescriptorType,
                     types.WrapperDescriptorType, types.ClassMethodDescriptorType)
_GEN_SEND_IDS = frozenset(map(id, (types.GeneratorType.send, types.GeneratorType.throw, types.CoroutineType.send,
                                   types.CoroutineType.throw, types.AsyncGeneratorType.asend, types.AsyncGeneratorType.athrow)))
_INPLACE_DUNDERS = frozenset({
    "__iadd__", "__isub__", "__imul__", "__itruediv__", "__ifloordiv__", "__imod__", "__ipow__", "__ilshift__",
    "__irshift__", "__iand__", "__ixor__", "__ior__", "__imatmul__", "__setitem__", "__delitem__",
})
_UNCOND_MUT_OPS = frozenset({
    "batch_norm_update_stats", "batch_norm_gather_stats", "batch_norm_gather_stats_with_counts",
    "fused_moving_avg_obs_fake_quant", "_fused_moving_avg_obs_fq_helper", "_cummax_helper", "_cummin_helper",
    "_flash_attention_forward_no_dropout_inplace", "_cudnn_attention_forward_no_dropout_inplace",
    "rrelu_with_noise", "fbgemm_linear_fp16_weight", "fbgemm_linear_fp16_weight_fp32_activation",
})
_BUILTIN_SAFE = frozenset({"len", "isinstance", "type", "id", "bool", "int", "float", "str"})
_TORCH_SAFE = frozenset({"add", "zeros_like", "ones_like", "empty_like", "full_like", "randn_like", "cat", "stack",
                         "rms_norm", "layer_norm", "group_norm", "batch_norm", "instance_norm", "linear", "conv1d",
                         "conv2d", "conv3d", "embedding", "embedding_bag", "matmul", "mm", "bmm", "addmm", "addcmul"})
_KITCHEN_SAFE = frozenset({"fp16_linear", "rms_rope_", "rms_rope_split_half", "rms_rope_split_half_"})
_KITCHEN_RO_ROPE = frozenset({"rms_rope_", "rms_rope_split_half_"})
_OPS_SAFE = frozenset({"linear_input_act", "linear_input_act_", "_try_quantized_linear_input_act", "_linear_residual", "cast_to_input"})

def is_inplace_attr(name: Any) -> bool:
    return type(name) is str and ((name.endswith("_") and not name.endswith("__") and name != "_") or name == "data" or name in _INPLACE_DUNDERS)

def is_native_tensor_mutator(val: Any, ro_rope_ids: frozenset[int] = frozenset()) -> bool:
    """True for native descriptors, builtins, or wrapped aliases that mutate a tensor or container in place."""
    from .vae_decode_reads import _MUTATING_OPERATORS

    v, wrapped = val, False
    for _ in range(8):
        if type(v) is staticmethod or type(v) is classmethod:
            v, wrapped = v.__func__, True
        elif type(v) is functools.partial:
            v, wrapped = v.func, True
        elif type(v) is types.MethodWrapperType and v.__name__ == "__call__":
            v = v.__self__
        else:
            break
    if (id(v) in _GEN_SEND_IDS or (wrapped and id(v) in ro_rope_ids)
            or (type(v) is types.GetSetDescriptorType and v.__name__ == "data")
            or (type(vmod := vars(type)["__module__"].__get__(type(v))) is str and vmod == "torch._ops")):
        return True
    return (any(type(v) is c for c in _NATIVE_CALLABLES) and type(name := getattr(v, "__name__", None)) is str
            and (is_inplace_attr(name) or name in _INPLACE_DUNDERS or name == "__set__" or name in _UNCOND_MUT_OPS
                 or (getattr(v, "__module__", None) in ("operator", "_operator") and name in _MUTATING_OPERATORS)))


def canonical_safe_callables() -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
    """Return exact object IDs of authentic safe-new-output, read-only rope, and ops underscore callables."""
    from .vae_decode_reads import is_plain_module

    safe_ids, ro_rope_ids, py_under_ids = set(), set(), set()
    b_ns = vars(builtins)
    for k in _BUILTIN_SAFE:
        v = b_ns.get(k)
        if (type(v) is types.BuiltinFunctionType or type(v) is type) and getattr(v, "__name__", None) == k:
            safe_ids.add(id(v))
    for mod_name, names in (("torch", _TORCH_SAFE), ("torch.nn.functional", _TORCH_SAFE),
                            ("comfy_kitchen", _KITCHEN_SAFE), ("comfy.ops", _OPS_SAFE)):
        if not is_plain_module(mod := sys.modules.get(mod_name)):
            continue
        mvars = vars(mod)
        for k in names:
            v = mvars.get(k)
            is_fn = type(v) is types.FunctionType and v.__globals__ is mvars and v.__code__.co_name == k
            if is_fn or (mod_name != "comfy.ops" and any(type(v) is c for c in _NATIVE_CALLABLES) and getattr(v, "__name__", None) == k):
                safe_ids.add(id(v))
                if mod_name == "comfy_kitchen" and k in _KITCHEN_RO_ROPE:
                    ro_rope_ids.add(id(v))
                elif mod_name == "comfy.ops" and k == "linear_input_act_":
                    py_under_ids.add(id(v))
    return frozenset(safe_ids), frozenset(ro_rope_ids), frozenset(py_under_ids)
