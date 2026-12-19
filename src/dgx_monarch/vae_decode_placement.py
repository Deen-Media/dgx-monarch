"""Static links and reviewed stock placement consumers for the VAE census.

The census still records the outer definition. No approval of a weight,
attention implementation or dispatch follows from these link checks.
"""

from __future__ import annotations
import __future__

import ast
import builtins
import contextlib
import functools
import hashlib
import stat
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import CodeType, FunctionType, ModuleType
from typing import Any

from .vae_decode_code import NoCensus, unwrapped
from .vae_decode_declarations import TILED
from .vae_decode_graph import _MISSING, _lookup, attributes, held
from .vae_decode_reads import _same_constant, reviewed_use

_SUPER_METHODS = frozenset({
    "comfy.ops.disable_weight_init.BatchNorm2d.forward",
    "comfy.ops.disable_weight_init.Conv1d.forward",
    "comfy.ops.disable_weight_init.ConvTranspose1d.forward",
    "comfy.ops.disable_weight_init.ConvTranspose2d.forward",
    "comfy.ops.disable_weight_init.Embedding.__init__",
    "comfy.ops.disable_weight_init.Embedding.forward",
    "comfy.ops.disable_weight_init.GroupNorm.forward",
    "comfy.ops.disable_weight_init.LayerNorm.forward",
    "comfy.ops.disable_weight_init.Linear.__init__",
    "comfy.ops.disable_weight_init.Linear.forward",
    "comfy.ops.disable_weight_init.RMSNorm.forward",
})
_OWN_WRAPPED = frozenset({"comfy.sd.VAE.decode_tiled", "comfy.sd.VAE.encode"})
_PLACEMENT_CONSUMERS: dict[str, frozenset[str]] = {
    "comfy.float.calc_mantissa": frozenset({"539d88bfa0e9e88c591f47a508d26427630c1c1f0eecb1c4b5dad9b396f64770"}),
    "comfy.float.stochastic_rounding": frozenset({"d8b4a626f39f35518a3a53488612506d55e79187edea23604f7507af5d38fa2a"}),
    "comfy.ldm.hunyuan_video.vae_refiner.RMS_norm.forward": frozenset({"8e09241306f24bbea2c7e9e20a6bd69635b67c48e94b5866dab969665667b06c"}),
    "comfy.ldm.lightricks.model.get_timestep_embedding": frozenset({"fb0fa201fafc2527afb61ca063e1efe0fd7ca92cc162c9d06ccfc9705e1ffbbc"}),
    "comfy.ldm.lightricks.vae.causal_video_autoencoder.Decoder.forward_orig": frozenset({"8f4dbb1101526f079eef6dcf5224a9cbeee3de4028c7c7c4d57357a96f37250a"}),
    "comfy.ldm.lightricks.vae.causal_video_autoencoder.Encoder._forward_chunk": frozenset({"fad9647d2a527deec8b7cf9302e35171cb4facb74315127ad28c0bcf84b657e8"}),
    "comfy.ldm.lightricks.vae.causal_video_autoencoder.Encoder.forward_orig": frozenset({"d0f101fbe59d7e9d6f20c34f1d8258f415f748d1eb942df2f4ee8df9c7183e0d"}),
    "comfy.ldm.lightricks.vae.causal_video_autoencoder.ResnetBlock3D._feed_spatial_noise": frozenset({"ea7b4d4edfc8770bc72642f7e1e61f3b13ca96779f2562456fe0898551ab0983"}),
    "comfy.ldm.lightricks.vae.causal_video_autoencoder.in_meta_context": frozenset({"d07c64f7dadc25a8d0618a8661c76e0997945ac45ba4f9fd74c56bfb4e25f134"}),
    "comfy.ldm.lightricks.vae.na_diffusion_decoder.LinearPixelShuffleUpsample.forward": frozenset({"753e71418a0bc00a4673e9d04f398e00bb84c00313db96fb321084a8533f87cb"}),
    "comfy.ldm.lightricks.vae.na_diffusion_decoder.NADiffusionDecoder.forward": frozenset({"d81fdfd06274bf3fb7d916d2c7b9b28373ab2c70ba99f7933cf021d85a519262"}),
    "comfy.ldm.lightricks.vae.na_diffusion_decoder.NeighborhoodAttention3D.forward": frozenset({"997bc799b232cd6f1ee6b72ff22cc49da7c3ec1b8ad43fb61433defb225b8c10"}),
    "comfy.ldm.lightricks.vae.na_diffusion_decoder.rope_inv_freqs": frozenset({"feeda67cb98b2eb677574cefe803e55f259011518bdaed284e59ed0ba40793ef"}),
    "comfy.ldm.minimax.vae.Attention.rms_rope": frozenset({"45781f3e6b3729edf6ec34ff1ec16d49d499a78d0761aa34a4d3e3c8d6a58f22"}),
    "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE._finalize_pixels": frozenset({"b2d90e9b544bfba3c690aa4a0c573a153997ecfdf108b8741d27c729181c0e71"}),
    "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.blend": frozenset({"9eadcd4d32053d14cd5a0a4148fd53f8a3ef66a6005521db5533a8e386d5981d"}),
    "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.encode": frozenset({"6c533c75c481ea5c5dcb16c2b53e491edad1f6d5637f7b9b4c6515b9b4b5f6a7"}),
    "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.tiled_decode": frozenset({"8ed1f9a3fd359718b9f63549f507fc9ad61d7987415b13de4b963348eac760f7"}),
    "comfy.ldm.minimax.vae.NonCausalViT3DDecoder.iter_decode": frozenset({"19a35ac0e253bc6381afa069a945f4cb945e3e011a425818b5a160780bfaee65"}),
    "comfy.ldm.minimax.vae.RotaryEmbeddingND.forward": frozenset({"9b83d265cb2a377499c213d58d7c0ab18ed01a3106c545a654e769d702ed7e3c"}),
    "comfy.ldm.minimax.vae.TransformerBlock._residual_scale": frozenset({"e8a2464016f20f0e8bce5a28332e9f74227958205d8a24583614e83b46f3a798"}),
    "comfy.ldm.minimax.vae.ViT3DDecoder.forward": frozenset({"25649f7ce98279fba18f21367802d414e22c0b8ee20b74952f252bc1c6f34ab3"}),
    "comfy.ldm.minimax.vae._kitchen_ndhwc": frozenset({"c5783535c1bbdbbf5eec1ccd255d9dbd3da02df19540b9b9ba6a07296d6a7fd4"}),
    "comfy.ldm.models.autoencoder.AutoencodingEngine.decode": frozenset({"4908be064cd9a40c2d617f669bdc7ee3cbabae2768ec1cde3aeb50ef107466b6"}),
    "comfy.ldm.models.autoencoder.AutoencodingEngineLegacy.decode": frozenset({"16b4dc71a9fbf58c3a191dcada3ac85b043a585c213c4b144c8df201874df9dd"}),
    "comfy.ldm.models.autoencoder.AutoencodingEngineLegacy.encode": frozenset({"41e2c21d93ab140d02538c4a1e5da5186cb5af94230bc208dc535a6b97acc189"}),
    "comfy.ldm.modules.diffusionmodules.model.Decoder.forward": frozenset({"69eb18bcbb1bc969a2394172c2ec9426d4518a6ee39c5be884829f4b58d6e3e7"}),
    "comfy.ldm.modules.diffusionmodules.model.Decoder.forward_fused": frozenset({"dcf9deea9a9caa34af8aed6525055c12127417b7400dfb7fe42e1627047b843b"}),
    "comfy.ldm.modules.diffusionmodules.model.Downsample.forward": frozenset({"1bfd16974ac648c0e2d8bae5755a72cffe642e1b6fc7ce0cdb3c5b5c6549ec0e"}),
    "comfy.ldm.modules.diffusionmodules.model.Encoder.forward": frozenset({"15caceafd187e0ba9f56547056f412a03fa8156fcddd421f25ed4a739d5fd958"}),
    "comfy.ldm.modules.diffusionmodules.model.ResnetBlock.forward": frozenset({"024db4754e32e94fe53e7f1c2bca464c2b271b8b7bcf25b5d992d676879dde6b"}),
    "comfy.ldm.modules.diffusionmodules.model.Upsample.forward": frozenset({"f2b01247e51f5c389760388876428070d51fe81e4c4d87a0d706867ac86839c9"}),
    "comfy.ldm.modules.diffusionmodules.model.fused_norm_served": frozenset({"1ea77761cbbac3f5c162118cc06d80a2bdc92cab97921af789ddf20d1c699eb7"}),
    "comfy.ldm.modules.diffusionmodules.model.strip_down": frozenset({"5803caa07a726fda6bfd30f3d0465d247b9b65ef08ab3ee53a359217b15c05d0"}),
    "comfy.ldm.modules.diffusionmodules.model.strip_rows": frozenset({"e2aa5de867dbb85c7a6025f0255c5ef8d7f10ff5b3d4a5c3fad1b2b753e375f2"}),
    "comfy.ldm.modules.distributions.distributions.DiagonalGaussianDistribution.__init__": frozenset({"b7a2224078039bf1e13ee62c587ac0b03a331a0c30ec8c08c497fe6ee4cc2dce"}),
    "comfy.ldm.modules.distributions.distributions.DiagonalGaussianDistribution.sample": frozenset({"17e174ebac13ce22d33240d97494288a9838dc027964dfa9f0e9fe4584114030"}),
    "comfy.ldm.util.get_obj_from_str": frozenset({"944503d9cb9ef37c8c2e8a6fb3dc762157a6d839f9752a9eef34d4de21914f6a"}),
    "comfy.ldm.wan.vae2_2.strip_apply": frozenset({"60c15889abdec87fae952f934faad6a19fe16019afd9efcc3cf73a1825e310aa"}),
    "comfy.memory_management.cat_gathered": frozenset({"43760507aaf67d7f0fca24b494dceee61191f6be564c91c6ddd64c582177f25c"}),
    "comfy.memory_management.interpret_gathered_like": frozenset({"3a60f810ea31d595cc2964144495651cc5cee65bab6c5e7083fa7272849115c8"}),
    "comfy.memory_management.read_tensor_file_slice_into": frozenset({"d55ad71d6d51c18cbf3f6899a934c0d24bfe0b0f278e14f4d264f5cf006953ad"}),
    "comfy.memory_management.vram_aligned_size": frozenset({"127ea51551204b60d5ccbf35b7a48bfaa8f480cd36243cf87ea22b1d03bb2336"}),
    "comfy.memory_management.write_tensor_file_slice": frozenset({"cd1016568de3077c45b0b998ec5cae83649341110e9c79205202366b971baad4"}),
    "comfy.model_management.cleanup_cast_module": frozenset({"37c83e74d852b1ef9b24e1f94c9d98b01d611a86acf3bd8545fd47128752ea8c"}),
    "comfy.model_management.get_torch_device": frozenset({
        "3b2224e4ab4d7f72bb5d1581bf03ea531448cc4d8f4b0fed2931d8890c80f65f",
        "d587fa2febc055f26ee4c6a66aa71e1307a9e2f5ec8d9296f25860cb5c90f00b",
    }),
    "comfy.model_management.intermediate_device": frozenset({"7624240b309098adb59a5fb1a006dc319ebbdaf1c39fa61f3f18b83356fa982d"}),
    "comfy.model_management.is_oom": frozenset({"edbf74309f735d8e6ae8ab3e76020654f177086e8aec6d5c0a9b19b27677e536"}),
    "comfy.model_management.mark_mmap_dirty": frozenset({"24c46cb36cfc8cd336b4c8f0be63a85a8252727fa6f9c72dcdb9ad316e975c27"}),
    "comfy.ops.CombinedLinear.__init__": frozenset({"84d24e875231686c2621563411e9c6c6ac55b66e34dac554cd545b4e204fdd1f"}),
    "comfy.ops.CombinedLinear.linear_input_act": frozenset({"225f7c331664c2be3231da3b4d4e87bc89f08cae347c8b43bb53c4da9e4e917e"}),
    "comfy.ops.CombinedLinear.prepare": frozenset({"f97668da7bdb2469b63d83a87c12773c67ce1a1262a614dc9910463cd9f40636"}),
    "comfy.ops.WritableWeight.access": frozenset({"0a5b6818d13e179f1d78e255dbf4331b4321fd133dfb7f4bb44bf528c27a02f1"}),
    "comfy.ops.WritableWeight.writeback": frozenset({"7c530e971936572c619c2feeb2949f45044eb697a7b469f57253af3a7e87477b"}),
    "comfy.ops._fp16_linear_wanted": frozenset({"e78bee6622fd9d295ed103bf3b690e31323db8574751e8a183b092574cdcc8d7"}),
    "comfy.ops._has_linear_cast_hooks": frozenset({"bb977ae5503b5a2fdd365eecb63cf80938b525d31e9da6005bb87ec14867a054"}),
    "comfy.ops.cast_modules_with_vbar": frozenset({
        "36152eb081fe2e674fb0455a2647901384fe5d6fec7b619ffde8cefbbe01e581",
        "a14dc4606cd12fb2698e0f31a39a43d47e85c75e3075c91a5925e06eafb41bcc",
    }),
    "comfy.ops.cast_to_input": frozenset({"9fd53aa140e2e8104eeca3cf676b50e038abc3613419edece5c1076475157df0"}),
    "comfy.ops.disable_weight_init.BatchNorm2d.forward": frozenset({"cf814e4ed8337c10997bf856139dbbb08007d8e4cc7027aceb56348643d06960"}),
    "comfy.ops.disable_weight_init.BatchNorm2d.forward_comfy_cast_weights": frozenset({"adf47d9fa5a1f83e5a3a99650c93dbed26acf07b8bbeea83c289db0a73e19515"}),
    "comfy.ops.disable_weight_init.Conv1d.forward": frozenset({"cf814e4ed8337c10997bf856139dbbb08007d8e4cc7027aceb56348643d06960"}),
    "comfy.ops.disable_weight_init.ConvTranspose1d.forward": frozenset({"cf814e4ed8337c10997bf856139dbbb08007d8e4cc7027aceb56348643d06960"}),
    "comfy.ops.disable_weight_init.ConvTranspose2d.forward": frozenset({"cf814e4ed8337c10997bf856139dbbb08007d8e4cc7027aceb56348643d06960"}),
    "comfy.ops.disable_weight_init.Embedding.__init__": frozenset({"f4661b8e2382a333c281577fd8b5a41eff9069357a1fdb286e617b50efb991db"}),
    "comfy.ops.disable_weight_init.Embedding.forward": frozenset({"140d3706256f2b6093b8b46e4cba20553ad5603d07ed683f2a28ab5e02c75265"}),
    "comfy.ops.disable_weight_init.Embedding.forward_comfy_cast_weights": frozenset({"14e6092045a80a5b47807219615ba0efeaca6b87608d730d1ec5e081bb59ac7b"}),
    "comfy.ops.disable_weight_init.Embedding.host_rows": frozenset({"9bde11e487b94ce1933fa6d5b00230beccb629ce399288ee7672b07142ffc43e"}),
    "comfy.ops.disable_weight_init.GroupNorm.forward": frozenset({"cf814e4ed8337c10997bf856139dbbb08007d8e4cc7027aceb56348643d06960"}),
    "comfy.ops.disable_weight_init.LayerNorm.forward": frozenset({"cf814e4ed8337c10997bf856139dbbb08007d8e4cc7027aceb56348643d06960"}),
    "comfy.ops.disable_weight_init.Linear.__init__": frozenset({"5eb3ec0e5aa40595c7dcc2bf9316fa1578d1577cddee0744e2b0cff0d18b4a79"}),
    "comfy.ops.disable_weight_init.Linear.forward": frozenset({"cf814e4ed8337c10997bf856139dbbb08007d8e4cc7027aceb56348643d06960"}),
    "comfy.ops.disable_weight_init.RMSNorm.forward": frozenset({"cf814e4ed8337c10997bf856139dbbb08007d8e4cc7027aceb56348643d06960"}),
    "comfy.ops.disable_weight_init._zero_init_parameter": frozenset({"21e958faa956cc4a10a8e544ae755dbd4bf4fb302675a9b6b5d51669ccbc6bf2"}),
    "comfy.ops.linear_input_act": frozenset({
        "9ff4f8e3703e5c96caabc348c3ae96608761acf4a2583023ce5df96bd246380a",
        "a2f319f5e20da37017627c853e2e678d681a14b98fe724899186b69d423be56f",
    }),
    "comfy.ops.materialize_meta_param": frozenset({"e566459f01caed4e839fc507dc5830ad9775af6deeb292e0f02f201885debb07"}),
    "comfy.ops.resolve_cast_module_with_vbar": frozenset({
        "0ddd3f91ab8caa024870c1ad0c6f0ba922863631c6c9967fb4dc89cbd0af31e1",
        "e2bf158c9b4732389f44a6f867f53a9796a5dc02d97ac1e7e937349b5a33d4c3",
    }),
    "comfy.pinned_memory._steal_pin": frozenset({"6c437a7c73371c336f472c7266f0f2563c9ee635cbbfc6d550871038ab3f1c4c"}),
    "comfy.pinned_memory.get_pin": frozenset({"8620d6e1bb37fa309c7f2b40ad14d41632cc6ce87f1b0ea4de1467730e86b4be"}),
    "comfy.rmsnorm.rms_norm": frozenset({"f44d7270fa70b234bcc39279a766b9f5c18c4d88ecc62749259c4b5a967060ab"}),
    "comfy.sd.VAE.__init__": frozenset({
        "cb2cc0808ac9b95688aa45c6a1b8c6285f6188e64a81ac4b99afb50e2897f89c",
        "e99afc91826bf1f270af547bc4a1df30612241ddc8e8c77ec0204f246b363b1b",
    }),
    "comfy.sd.VAE._decode_tiled_owned": frozenset({"0dfe85db5aa32171efb798a577254fe1bafc4297f6966a637c8bf5ab0cd7b6bb"}),
    "comfy.sd.VAE._encode_tiled_owned": frozenset({"658ede1d290dfd58701b00d86b22bfdb6f62c45e24abdf48f41e75c371fd2cb3"}),
    "comfy.sd.VAE.clone": frozenset({
        "70e78f8a5359958a8bd4be8601fa947985932948d1cd17fe4edf6ff8dc144716",
        "9d97861ab37c5db8093b3e8e475067231a49f80ee931666886385c2108e3377c",
    }),
    "comfy.sd.VAE.decode_tiled": frozenset(TILED["comfy.sd.VAE.decode_tiled"]),
    "comfy.sd.VAE.decode_tiled_": frozenset({"b30dec6f0eaf0382697583647246ec873516b6cbee21541e91481aff01a02ab6"}),
    "comfy.sd.VAE.decode_tiled_1d": frozenset({"db06dc156ec2f4f0e32f65cdb6ed1e33057c59b7613aaec6ad64b248d565dad6"}),
    "comfy.sd.VAE.encode": frozenset({
        "15071df909064a197dbc33abebf03f8ec5dd8ac302b6ed043709ce7b38ff9f0c",
        "9140fd621d8829d42b68dba8fe32a66fd81bccc9823b48251b69d4ed38eca287",
    }),
    "comfy.sd.VAE.encode_tiled": frozenset({
        "23afba2f736bfe660d448146d47a95308ec65df83239ffebf3e9e8b2f77f464e",
        "5c1450f1b5e6cbc3a795e36087ebad6ede9c66ed767fabb02244db257c15a49c",
    }),
    "comfy.sd.VAE.encode_tiled_": frozenset({"230d27c5b8ad1db6aa88dc7aa241b3e14e46769eb0feb8cef028e57c5900a498"}),
    "comfy.sd.VAE.encode_tiled_1d": frozenset({"0ef66cb8caac18945385bccc8c0ad2424c9e0aa0a1815e18ec5f51c470fe62d1"}),
    "comfy.sd.VAE.encode_tiled_3d": frozenset({"2b8fe90d91569b2de30012a7ee4d5709984ff4ea1e51a5f77b52321fb4ce9d14"}),
    "comfy.sd.VAE.is_dynamic": frozenset({"c2ef276c98bc06f1b63cb820d99fee49e12131fe258bd93b8152d142e1a7e34a"}),
    "comfy.sd.VAE.prepare_decode": frozenset({"a0bfb9a173d66076cac8e963d21ecee32861bd8f30ccad05165a2f5c19d63093"}),
    "comfy.sd.VAE.seamless_pad": frozenset({"af3cff0ecaa3b4caef47ebef80e6510ebfdfc0661cd6ac4be344860ad06372c6"}),
}


def _field(obj: Any, key: str) -> Any:
    data = attributes(obj)
    if key not in data or _lookup(type(obj), key) is not _MISSING:
        raise NoCensus(f"the decoder has an unverified placement field {key}")
    return data[key]


def check_links(vae: Any, model: Any) -> Any:
    """Require all four live links. Never follow a property or a fallback lookup."""
    patcher = _field(vae, "patcher")
    if (_field(vae, "first_stage_model") is not model or _field(model, "current_patcher") is not patcher
            or _field(patcher, "model") is not model):
        raise NoCensus("the current VAE placement does not point back to the same model and patcher")
    return patcher


def check_patcher(patcher: Any) -> None:
    for key in ("callbacks", "wrappers", "injections", "object_patches", "weight_wrapper_patches",
                "hook_patches", "cached_hook_patches", "patches", "hook_backup", "backup", "backup_buffers",
                "object_patches_backup"):
        value = _field(patcher, key)
        if type(value) is not dict or value:
            raise NoCensus(f"the current patcher holds unverified {key}")
    if (any(_field(patcher, key) is not None for key in ("current_hooks", "forced_hooks", "hook_patches_backup"))
            or _field(patcher, "is_injected") is not False or _field(patcher, "force_cast_weights") is not False):
        raise NoCensus("the current patcher may inject a hook or override a cast")


def check_transfers(node: Any) -> None:
    own = held(node)
    for key in ("_v", "_v_signature", "_pin_state", "_prefetch", "dynamic_vbars"):
        if key in own or _lookup(type(node), key) is not _MISSING:
            raise NoCensus("the decoder may have an outstanding or lazy weight transfer")
    for key in ("weight_lowvram_function", "bias_lowvram_function", "_compiled_call_impl"):
        value = _lookup(type(node), key)
        if own.get(key) is not None or (value is not _MISSING and value is not None):
            raise NoCensus(f"the decoder has an unverified {key}")
    for key in ("comfy_cast_weights", "comfy_force_cast_weights", "comfy_need_lazy_init_bias"):
        value = _lookup(type(node), key)
        if own.get(key, False) is not False or (value is not _MISSING and value is not False):
            raise NoCensus(f"the decoder may require an unverified {key}")


def _live_module(name: str) -> ModuleType | None:
    module = sys.modules.get(name)
    if (type(module) is not ModuleType or type(vars(module).get("__name__")) is not str
            or vars(module)["__name__"] != name):
        return None
    parent, _, child = name.rpartition(".")
    if parent:
        parent_mod = _live_module(parent)
        if parent_mod is None or vars(parent_mod).get(child) is not module:
            return None
    return module


@functools.lru_cache(maxsize=64)
def _file_imports(path: Path, stamp: tuple[int, ...]) -> tuple[int, bytes] | None:
    del stamp
    with path.open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20:
        return None
    tree = ast.parse(raw)
    flags = 0
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                if any(alias.name == "annotations" for alias in node.names):
                    flags = __future__.annotations.compiler_flag
                continue
            for alias in node.names:
                bound = alias.asname or alias.name
                if bound != "*" and bound.isidentifier():
                    names.add(bound)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if bound.isidentifier():
                    names.add(bound)
    lexical = b"import " + b", ".join(name.encode("ascii") for name in sorted(names)) + b"\n" if names else b""
    return flags, lexical


@functools.lru_cache(maxsize=256)
def _compiled_placement(path: Path, name: str, line: int, stamp: tuple[int, ...], role: str) -> CodeType | None:
    imports = _file_imports(path, stamp)
    if imports is None:
        return None
    flags, lexical = imports
    with path.open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20:
        return None
    parts = raw.split(b"\n", line - 1)
    if len(parts) != line:
        return None
    owner, _, method = name.rpartition(".")
    indent = b"    " * name.count(".")
    lines = parts[-1].split(b"\n", 1026)
    if role == "comfy.ops.disable_weight_init._zero_init_parameter":
        if not lines or lines[0] != indent + b"@staticmethod":
            return None
        lines = lines[1:]
    elif role == "comfy.ops.WritableWeight.access":
        if not lines or lines[0] != indent + b"@contextlib.contextmanager":
            return None
        lines = lines[1:]
    if not lines or not lines[0].startswith(indent + b"def " + method.encode() + b"("):
        return None
    end = 1
    while end < len(lines) and (not lines[end] or lines[end].startswith((indent + b" ", indent + b")"))):
        end += 1
    if end > 1024:
        return None
    plain = b"\n".join(row[len(indent):] for row in lines[:end]).rstrip(b"\n") + b"\n"
    if len(plain) > (1 << 17) or hashlib.sha256(plain).hexdigest() not in _PLACEMENT_CONSUMERS[role]:
        return None
    source = plain
    for cls in reversed(owner.split(".") if owner else []):
        indented = b"\n".join(b"    " + row if row else b"" for row in source.split(b"\n"))
        source = b"class " + cls.encode() + b":\n" + indented
    unit = compile(lexical + source, str(path), "exec", flags=flags, dont_inherit=True)
    for _ in name.split("."):
        unit, = (part for part in unit.co_consts if type(part) is CodeType)
    return unit

def _contextmanager_target(entry: Any, fn: FunctionType) -> bool:
    cm = vars(contextlib).get("contextmanager")
    if (type(entry) is not FunctionType or entry.__globals__ is not vars(contextlib) or type(cm) is not FunctionType
            or not any(c is entry.__code__ for c in cm.__code__.co_consts) or entry.__code__.co_freevars != ("func",)
            or entry.__closure__ is None or len(entry.__closure__) != 1 or vars(entry).get("__wrapped__") is not fn):
        return False
    try:
        return entry.__closure__[0].cell_contents is fn
    except ValueError:
        return False

def contextmanager_wrapped(entry: Any) -> FunctionType | None:
    fn = vars(entry).get("__wrapped__") if type(entry) is FunctionType else None
    return fn if type(fn) is FunctionType and _contextmanager_target(entry, fn) else None

def is_asynccontextmanager(entry: Any) -> bool:
    cm = vars(contextlib).get("asynccontextmanager")
    return (type(entry) is FunctionType and entry.__globals__ is vars(contextlib)
            and type(cm) is FunctionType and any(c is entry.__code__ for c in cm.__code__.co_consts))

@functools.lru_cache(maxsize=32)
def _compiled_external(path: Path, name: str, line: int, stamp: tuple[int, ...],
                       decorator: bytes | None = None) -> CodeType | None:
    imports = _file_imports(path, stamp)
    if imports is None:
        return None
    flags, lexical = imports
    with path.open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20:
        return None
    parts = raw.split(b"\n", line - 1)
    if len(parts) != line:
        return None
    lines = parts[-1].split(b"\n", 1026)
    if decorator is not None:
        if not lines or lines[0] != decorator:
            return None
        lines = lines[1:]
    if not lines or not lines[0].startswith(b"def " + name.encode() + b"("):
        return None
    end = 1
    while end < len(lines) and (not lines[end] or lines[end].startswith((b" ", b")"))):
        end += 1
    if end > 1024:
        return None
    plain = b"\n".join(lines[:end]).rstrip(b"\n") + b"\n"
    if len(plain) > (1 << 17):
        return None
    unit = compile(lexical + plain, str(path), "exec", flags=flags, dont_inherit=True)
    sub, = (part for part in unit.co_consts if type(part) is CodeType)
    return sub


def _verified_external_fn(fn: Any, source: ModuleType, module: str, attr: str, suffix: tuple[str, ...],
                          *, decorator: bytes | None = None) -> bool:
    namespace = vars(source)
    filename = namespace.get("__file__")
    spec = namespace.get("__spec__")
    if (type(fn) is not FunctionType or fn.__globals__ is not namespace or fn.__builtins__ is not vars(builtins)
            or fn.__module__ != module or fn.__name__ != attr or fn.__qualname__ != attr
            or fn.__closure__ is not None or "__wrapped__" in vars(fn)
            or type(filename) is not str or type(spec) is not ModuleSpec
            or type(spec.name) is not str or spec.name != module
            or type(spec.origin) is not str or spec.origin != filename):
        return False
    code = fn.__code__
    line = code.co_firstlineno
    if code.co_qualname != attr or code.co_filename != filename or not 1 <= line <= 16384:
        return False
    path = Path(filename)
    try:
        if not path.is_absolute() or path.parts[-len(suffix):] != suffix:
            return False
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1 << 20:
            return False
        stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return _same_constant(code, _compiled_external(path, attr, line, stamp, decorator))
    except (OSError, ValueError, SyntaxError):
        return False


def _disable_dynamo_inner(wrapper: Any, source: ModuleType) -> FunctionType | None:
    compile_mod = _live_module("torch._compile")
    if compile_mod is None or type(wrapper) is not FunctionType or wrapper.__globals__ is not vars(compile_mod):
        return None
    dd = vars(compile_mod).get("_disable_dynamo")
    if (type(dd) is not FunctionType
            or not _verified_external_fn(dd, compile_mod, "torch._compile", "_disable_dynamo", ("torch", "_compile.py"))
            or not any(c is wrapper.__code__ for c in dd.__code__.co_consts)
            or wrapper.__code__.co_freevars != ("fn", "recursive") or wrapper.__closure__ is None
            or len(wrapper.__closure__) != 2):
        return None
    try:
        inner = wrapper.__closure__[0].cell_contents
        recursive = wrapper.__closure__[1].cell_contents
    except ValueError:
        return None
    if (recursive is not True or type(inner) is not FunctionType
            or vars(wrapper).get("__wrapped__") is not inner
            or "__dynamo_disable" in vars(inner)):
        return None
    if not _verified_external_fn(inner, source, "torch.utils.checkpoint", "checkpoint",
                                 ("torch", "utils", "checkpoint.py"), decorator=b"@torch._disable_dynamo"):
        return None
    return inner


def _external_placement(fn: FunctionType, module: str) -> bool:
    spec = {"torch.cuda": ("synchronize", ("torch", "cuda", "__init__.py")),
            "comfy_kitchen": ("memmove", ("comfy_kitchen", "__init__.py")),
            "torch.nn.functional": ("interpolate", ("torch", "nn", "functional.py"))}.get(module)
    if spec is not None:
        attr, suffix = spec
        source = _live_module(module)
        return (source is not None and vars(source).get(attr) is fn
                and _verified_external_fn(fn, source, module, attr, suffix))
    if module == "torch.utils.checkpoint":
        if (source := _live_module(module)) is None:
            return False
        entry = vars(source).get("checkpoint")
        if entry is fn and _verified_external_fn(fn, source, module, "checkpoint", ("torch", "utils", "checkpoint.py")):
            return True
        inner = _disable_dynamo_inner(entry, source)
        return inner is not None and (fn is entry or fn is inner)
    return False


def reviewed_placement_consumer(fn: Any) -> bool:
    """Prove a live placement consumer matches an individually reviewed stock function."""
    if type(fn) is not FunctionType or fn.__builtins__ is not vars(builtins) or type(fn.__module__) is not str:
        return False
    module = fn.__module__
    if _external_placement(fn, module):
        return True
    if not module.startswith(("comfy.", "comfy_aimdo.")):
        return False
    source = _live_module(module)
    if source is None:
        return False
    if reviewed_use(fn, module):
        return True
    if vars(source) is not fn.__globals__:
        return False
    namespace = vars(source)
    filename = namespace.get("__file__")
    spec = namespace.get("__spec__")
    code = fn.__code__
    name = code.co_qualname
    role = f"{module}.{name}"
    if (role not in _PLACEMENT_CONSUMERS or type(filename) is not str or type(spec) is not ModuleSpec
            or type(spec.name) is not str or spec.name != module
            or type(spec.origin) is not str or spec.origin != filename
            or code.co_filename != filename or fn.__name__ != name.rpartition(".")[2]
            or fn.__qualname__ != name or "__wrapped__" in vars(fn)):
        return False
    entry: Any = source
    owner = None
    for segment in name.split("."):
        if type(entry) is ModuleType:
            entry = vars(entry).get(segment)
        elif type(entry) is type:
            owner = entry
            entry = vars(type)["__dict__"].__get__(entry).get(segment)
        else:
            return False
    if fn.__closure__ is not None:
        if role not in _SUPER_METHODS or code.co_freevars != ("__class__",) or len(fn.__closure__) != 1:
            return False
        try:
            if fn.__closure__[0].cell_contents is not owner:
                return False
        except ValueError:
            return False
    if ((role == "comfy.ops.disable_weight_init._zero_init_parameter" and (type(entry) is not staticmethod or entry.__func__ is not fn))
            or (role == "comfy.ops.WritableWeight.access" and not _contextmanager_target(entry, fn))
            or (role in _OWN_WRAPPED and unwrapped(entry) is not fn)
            or (role not in ("comfy.ops.disable_weight_init._zero_init_parameter", "comfy.ops.WritableWeight.access", *_OWN_WRAPPED) and entry is not fn)):
        return False
    path = Path(filename)
    suffix = (*tuple(module.split("."))[:-1], module.split(".")[-1] + ".py")
    line = code.co_firstlineno
    try:
        if not path.is_absolute() or path.parts[-len(suffix):] != suffix or not 1 <= line <= 16384:
            return False
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1 << 20:
            return False
        return _same_constant(code, _compiled_placement(path, name, line, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns), role))
    except (OSError, ValueError, SyntaxError):
        return False


def dead_class_methods(reader: Any, dead_cls: set[int]) -> set[FunctionType]:
    """Return inactive class methods and verified contextmanager generators unreachable outside dead classes."""
    from .vae_decode_reads import walk_values

    ext_ids: set[int] = set()
    def _mark(x: Any) -> bool:
        if type(x) is FunctionType:
            ext_ids.add(id(x))
        return False
    if walk_values([val for _, _, _, val, _ in reader.external_reads], _mark):
        return set()
    cand = {fn for cid in dead_cls for val in vars(type)["__dict__"].__get__(reader._classes[cid][0]).values()
            if type(fn := val.__func__ if (type(val) is staticmethod or type(val) is classmethod) else val) is FunctionType}
    dead = {fn for fn in cand if id(fn) not in ext_ids and reader.fn_sources.get(id(fn), {None}) <= dead_cls}
    cm = [(fn, w) for fn in dead if (w := contextmanager_wrapped(fn)) is not None and (w.__code__.co_flags & 0x20)]
    return dead | {w for _, w in cm if id(w) not in ext_ids and reader.fn_sources.get(id(w), {None}) <= (dead_cls | {id(fn) for fn, _ in cm})}
