"""Adaptive masked blending attack for BackdoorBench.

Training uses a randomly block-masked blending trigger for both poison and cover
samples. Testing uses the complete blending trigger.
"""

import argparse
import math
import sys
from typing import Optional

import numpy as np
import yaml
from PIL import Image

sys.path = ["./"] + sys.path

from attack.adaptive_common import AdaptiveCoverAttackMixin
from attack.badnet import BadNet, add_common_attack_args


_RESAMPLING = getattr(Image, "Resampling", Image)


def _to_rgb_array(image: Image.Image, size_hw) -> np.ndarray:
    height, width = int(size_hw[0]), int(size_hw[1])
    return np.asarray(
        image.convert("RGB").resize((width, height), _RESAMPLING.BILINEAR),
        dtype=np.float32,
    )


class AdaptiveMaskedBlendTransform:
    def __init__(
        self,
        trigger_path: str,
        image_size_hw,
        alpha: float,
        pieces: int = 16,
        mask_rate: float = 0.5,
        random_mask: bool = True,
        seed: int = 0,
    ):
        self.image_size_hw = tuple(int(x) for x in image_size_hw[:2])
        self.alpha = float(alpha)
        self.pieces = int(pieces)
        self.mask_rate = float(mask_rate)
        self.random_mask = bool(random_mask)
        self.seed = int(seed)

        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")
        if not 0.0 <= self.mask_rate <= 1.0:
            raise ValueError(
                f"mask_rate must be in [0, 1], got {self.mask_rate}"
            )

        grid_side = math.isqrt(self.pieces)
        if grid_side * grid_side != self.pieces:
            raise ValueError(f"pieces must be a perfect square, got {self.pieces}")
        height, width = self.image_size_hw
        if height % grid_side != 0 or width % grid_side != 0:
            raise ValueError(
                "Image height and width must be divisible by sqrt(pieces): "
                f"image_size={self.image_size_hw}, pieces={self.pieces}"
            )
        self.grid_side = grid_side
        self.masked_pieces = int(round(self.mask_rate * self.pieces))

        with Image.open(trigger_path) as trigger_image:
            self.trigger = _to_rgb_array(trigger_image, self.image_size_hw)

    def _make_mask(self, image_serial_id: Optional[int]) -> np.ndarray:
        height, width = self.image_size_hw
        if not self.random_mask or self.masked_pieces == 0:
            return np.ones((height, width, 1), dtype=np.float32)

        sample_seed = self.seed if image_serial_id is None else self.seed + int(image_serial_id)
        rng = np.random.default_rng(sample_seed)
        selected = rng.choice(
            self.pieces, size=self.masked_pieces, replace=False
        )

        mask = np.ones((height, width), dtype=np.float32)
        block_h = height // self.grid_side
        block_w = width // self.grid_side
        for piece_index in selected:
            row = int(piece_index) // self.grid_side
            col = int(piece_index) % self.grid_side
            mask[
                row * block_h : (row + 1) * block_h,
                col * block_w : (col + 1) * block_w,
            ] = 0.0
        return mask[..., None]

    def __call__(self, image, target=None, image_serial_id=None):
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image).astype(np.uint8))
        clean = _to_rgb_array(image, self.image_size_hw)
        mask = self._make_mask(image_serial_id)
        poisoned = clean + self.alpha * mask * (self.trigger - clean)
        return Image.fromarray(np.clip(poisoned, 0, 255).astype(np.uint8))


class AdaptiveBlend(AdaptiveCoverAttackMixin, BadNet):
    @classmethod
    def set_bd_args(cls, parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        parser = add_common_attack_args(parser)
        parser.add_argument("--attack_trigger_img_path", type=str)
        parser.add_argument("--attack_train_blended_alpha", type=float)
        parser.add_argument("--attack_test_blended_alpha", type=float)
        parser.add_argument("--cover_rate", type=float)
        parser.add_argument("--pieces", type=int)
        parser.add_argument("--mask_rate", type=float)
        parser.add_argument("--adaptive_mask_seed", type=int)
        parser.add_argument(
            "--bd_yaml_path",
            type=str,
            default="./config/attack/adaptive_blend/default.yaml",
        )
        return parser

    def add_bd_yaml_to_args(self, args):
        with open(args.bd_yaml_path, "r", encoding="utf-8") as file:
            defaults = yaml.safe_load(file)
        defaults.update({k: v for k, v in vars(args).items() if v is not None})
        args.__dict__ = defaults

    def build_train_bd_transform(self, poison_indices, cover_indices):
        return AdaptiveMaskedBlendTransform(
            trigger_path=self.args.attack_trigger_img_path,
            image_size_hw=self.args.img_size,
            alpha=self.args.attack_train_blended_alpha,
            pieces=self.args.pieces,
            mask_rate=self.args.mask_rate,
            random_mask=True,
            seed=self.args.adaptive_mask_seed,
        )

    def build_test_bd_transform(self):
        return AdaptiveMaskedBlendTransform(
            trigger_path=self.args.attack_trigger_img_path,
            image_size_hw=self.args.img_size,
            alpha=self.args.attack_test_blended_alpha,
            pieces=self.args.pieces,
            mask_rate=0.0,
            random_mask=False,
            seed=self.args.adaptive_mask_seed,
        )


if __name__ == "__main__":
    attack = AdaptiveBlend()
    parser = argparse.ArgumentParser(description=sys.argv[0])
    parser = attack.set_args(parser)
    parser = attack.set_bd_args(parser)
    args = parser.parse_args()
    attack.add_bd_yaml_to_args(args)
    attack.add_yaml_to_args(args)
    args = attack.process_args(args)
    attack.prepare(args)
    attack.stage1_non_training_data_prepare()
    attack.stage2_training()
