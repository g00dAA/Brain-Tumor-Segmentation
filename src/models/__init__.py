from src.models.swin_unet import SwinUNet
from src.models.swin_unet_variants import build_swin_variant
from src.models.unet import UNet


def build_model(cfg: dict):
    """Build a model from its config dict, e.g. {"name": "swin_unet"} or {"name": "unet", "base": 20}."""
    name = cfg["name"]
    if name == "swin_unet":
        C = cfg.get("C", 32)
        if cfg.get("standard_mlp") or cfg.get("drop_path", 0) > 0:
            return build_swin_variant(C, cfg.get("standard_mlp", False), cfg.get("drop_path", 0.0))
        # original configuration: SwinUNet(224, 224, 3, 32, 1, 3, 4)
        return SwinUNet(224, 224, 3, C, 1, 3, 4)
    if name == "unet":
        return UNet(in_ch=3, num_class=1, base=cfg.get("base", 20))
    raise ValueError(f"unknown model {name}")
