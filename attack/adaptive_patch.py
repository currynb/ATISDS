"""Multi-trigger Adaptive Patch attack for BackdoorBench.

The default trigger configuration matches the four trigger files shipped with
this package:

- phoenix_corner_32.png
- firefox_corner_32.png
- badnet_patch4_32.png
- trojan_square_32.png

During training, poison samples and cover samples are divided approximately
evenly among the configured triggers. Each modified training sample receives
exactly one trigger. During testing, all configured test triggers are composed
on every attacked image.
"""

import argparse
import os
import sys
from typing import Dict, Optional, Sequence

import numpy as np
import yaml
from PIL import Image

sys.path = ["./"] + sys.path

from attack.adaptive_common import AdaptiveCoverAttackMixin
from attack.badnet import BadNet, add_common_attack_args


_RESAMPLING = getattr(Image, "Resampling", Image)

DEFAULT_TRIGGER_DIR = "./resource/adaptive_patch"
DEFAULT_TRIGGER_NAMES = [
    "phoenix_corner_32.png",
    "firefox_corner_32.png",
    "badnet_patch4_32.png",
    "trojan_square_32.png",
]
DEFAULT_ALPHA_BY_NAME = {
    "phoenix_corner_32.png": 0.5,
    "firefox_corner_32.png": 0.2,
    "badnet_patch4_32.png": 0.5,
    "trojan_square_32.png": 0.3,
}


def _normalize_optional_paths(
    paths: Optional[Sequence[str]], count: int
) -> Sequence[Optional[str]]:
    if paths is None or len(paths) == 0:
        return [None] * count
    if len(paths) != count:
        raise ValueError(
            f"Expected {count} mask paths, but received {len(paths)}: {paths}"
        )
    return [
        None if str(path).lower() in {"none", "null", "-"} else str(path)
        for path in paths
    ]


def _resolve_trigger_path(path_or_name: str, trigger_dir: str) -> str:
    """Resolve a trigger supplied as an absolute path, relative path, or name."""
    value = os.path.expanduser(str(path_or_name))
    candidates = []

    if os.path.isabs(value):
        candidates.append(value)
    else:
        # Keep a valid user-provided relative path unchanged.
        candidates.append(value)
        # A bare filename is normally stored below resource/adaptive_patch.
        candidates.append(os.path.join(trigger_dir, value))
        candidates.append(os.path.join(trigger_dir, os.path.basename(value)))

    checked = []
    for candidate in candidates:
        normalized = os.path.normpath(candidate)
        if normalized in checked:
            continue
        checked.append(normalized)
        if os.path.isfile(normalized):
            return normalized

    raise FileNotFoundError(
        "Trigger file was not found. Requested: "
        f"{path_or_name!r}; checked: {checked}. "
        f"Put the file in {trigger_dir!r} or pass its full path."
    )


def _default_alphas_for_paths(paths: Sequence[str]) -> Sequence[float]:
    return [
        float(DEFAULT_ALPHA_BY_NAME.get(os.path.basename(path), 0.2))
        for path in paths
    ]


def _normalize_alphas(
    alphas: Optional[Sequence[float]], paths: Sequence[str], field_name: str
) -> Sequence[float]:
    if alphas is None or len(alphas) == 0:
        values = list(_default_alphas_for_paths(paths))
    elif len(alphas) == 1 and len(paths) > 1:
        values = [float(alphas[0])] * len(paths)
    elif len(alphas) == len(paths):
        values = [float(value) for value in alphas]
    else:
        raise ValueError(
            f"{field_name} must contain either one value or one value per trigger: "
            f"received {len(alphas)} alpha values for {len(paths)} triggers"
        )

    for alpha in values:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"All alpha values must be in [0, 1], got {values}")
    return values


def _resolve_trigger_group(
    explicit_paths: Optional[Sequence[str]],
    trigger_names: Optional[Sequence[str]],
    trigger_dir: str,
    alphas: Optional[Sequence[float]],
    alpha_field_name: str,
):
    # Explicit paths have priority. Otherwise, use names from YAML/CLI, then the
    # built-in filenames that match the packaged resources.
    requested = list(explicit_paths or trigger_names or DEFAULT_TRIGGER_NAMES)
    paths = [_resolve_trigger_path(item, trigger_dir) for item in requested]
    resolved_alphas = _normalize_alphas(alphas, paths, alpha_field_name)
    return paths, resolved_alphas


def _infer_mask_from_trigger(trigger_rgb: np.ndarray) -> np.ndarray:
    """Infer a patch mask while supporting black- and white-background files.

    The four packaged triggers use black backgrounds, but this implementation
    also handles white or other flat backgrounds. The dominant border color is
    treated as the background. If that produces an empty mask, it falls back to
    the original non-black-pixel rule.
    """
    border = np.concatenate(
        [
            trigger_rgb[0, :, :],
            trigger_rgb[-1, :, :],
            trigger_rgb[:, 0, :],
            trigger_rgb[:, -1, :],
        ],
        axis=0,
    )
    colors, counts = np.unique(border.reshape(-1, 3), axis=0, return_counts=True)
    background = colors[int(np.argmax(counts))].astype(np.float32)
    distance = np.max(np.abs(trigger_rgb.astype(np.float32) - background), axis=2)
    mask = (distance > 2.0).astype(np.float32)

    if not np.any(mask):
        mask = np.any(trigger_rgb > 0.0, axis=2).astype(np.float32)
    return mask[..., None]


class PatchSpec:
    def __init__(
        self,
        trigger_path: str,
        alpha: float,
        image_size_hw,
        mask_path: Optional[str] = None,
    ):
        self.trigger_path = trigger_path
        self.alpha = float(alpha)
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {self.alpha}")

        height, width = int(image_size_hw[0]), int(image_size_hw[1])
        self.image_size_hw = (height, width)

        with Image.open(trigger_path) as image:
            rgba = image.convert("RGBA").resize(
                (width, height), _RESAMPLING.NEAREST
            )
            rgba_array = np.asarray(rgba, dtype=np.float32)
            self.trigger = rgba_array[..., :3]
            embedded_alpha = rgba_array[..., 3] / 255.0

        if mask_path is None:
            auto_mask_path = os.path.join(
                os.path.dirname(trigger_path),
                "mask_" + os.path.basename(trigger_path),
            )
            mask_path = auto_mask_path if os.path.isfile(auto_mask_path) else None

        if mask_path is not None:
            with Image.open(mask_path) as image:
                mask = np.asarray(
                    image.convert("L").resize(
                        (width, height), _RESAMPLING.NEAREST
                    ),
                    dtype=np.float32,
                ) / 255.0
            self.mask = np.clip(mask, 0.0, 1.0)[..., None]
        elif np.any(embedded_alpha < 1.0):
            self.mask = np.clip(embedded_alpha, 0.0, 1.0)[..., None]
        else:
            self.mask = _infer_mask_from_trigger(self.trigger)

        if not np.any(self.mask > 0.0):
            raise ValueError(f"The inferred trigger mask is empty: {trigger_path}")

    def apply(self, image_array: np.ndarray) -> np.ndarray:
        return image_array + self.alpha * self.mask * (self.trigger - image_array)


class AdaptivePatchTransform:
    def __init__(
        self,
        trigger_paths: Sequence[str],
        alphas: Sequence[float],
        image_size_hw,
        mask_paths: Optional[Sequence[str]] = None,
        index_to_trigger: Optional[Dict[int, int]] = None,
        compose_all: bool = False,
    ):
        if len(trigger_paths) == 0:
            raise ValueError("At least one trigger path is required")
        if len(trigger_paths) != len(alphas):
            raise ValueError(
                "trigger_paths and alphas must have the same length: "
                f"{len(trigger_paths)} != {len(alphas)}"
            )

        normalized_masks = _normalize_optional_paths(mask_paths, len(trigger_paths))
        self.image_size_hw = tuple(int(x) for x in image_size_hw[:2])
        self.specs = [
            PatchSpec(path, alpha, self.image_size_hw, mask_path)
            for path, alpha, mask_path in zip(
                trigger_paths, alphas, normalized_masks
            )
        ]
        self.index_to_trigger = index_to_trigger or {}
        self.compose_all = bool(compose_all)

    def __call__(self, image, target=None, image_serial_id=None):
        height, width = self.image_size_hw
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image).astype(np.uint8))
        output = np.asarray(
            image.convert("RGB").resize(
                (width, height), _RESAMPLING.BILINEAR
            ),
            dtype=np.float32,
        )

        if self.compose_all:
            for spec in self.specs:
                output = spec.apply(output)
        else:
            if image_serial_id is None:
                raise ValueError(
                    "image_serial_id is required for the adaptive training transform"
                )
            trigger_id = self.index_to_trigger.get(int(image_serial_id))
            if trigger_id is None:
                raise KeyError(
                    f"No training trigger assignment for sample {image_serial_id}"
                )
            output = self.specs[int(trigger_id)].apply(output)

        return Image.fromarray(np.clip(output, 0, 255).astype(np.uint8))


def _balanced_trigger_assignment(
    poison_indices: np.ndarray,
    cover_indices: np.ndarray,
    trigger_count: int,
) -> Dict[int, int]:
    if trigger_count <= 0:
        raise ValueError("trigger_count must be positive")

    assignment: Dict[int, int] = {}
    for selected_indices in (np.sort(poison_indices), np.sort(cover_indices)):
        if len(selected_indices) == 0:
            continue
        for trigger_id, group in enumerate(
            np.array_split(selected_indices, trigger_count)
        ):
            for index in group:
                assignment[int(index)] = int(trigger_id)
    return assignment


class AdaptivePatch(AdaptiveCoverAttackMixin, BadNet):
    @classmethod
    def set_bd_args(cls, parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        parser = add_common_attack_args(parser)

        parser.add_argument(
            "--trigger_dir",
            type=str,
            default=None,
            help=(
                "Directory containing adaptive patch triggers. The default is "
                "./resource/adaptive_patch."
            ),
        )
        parser.add_argument(
            "--attack_train_trigger_names",
            nargs="+",
            type=str,
            default=None,
            help="Training trigger filenames relative to --trigger_dir.",
        )
        parser.add_argument(
            "--attack_test_trigger_names",
            nargs="+",
            type=str,
            default=None,
            help="Test trigger filenames relative to --trigger_dir.",
        )

        # Retain the old path-based arguments for backward compatibility.
        parser.add_argument(
            "--attack_train_trigger_paths", nargs="+", type=str, default=None
        )
        parser.add_argument(
            "--attack_train_trigger_alphas", nargs="+", type=float, default=None
        )
        parser.add_argument(
            "--attack_train_mask_paths", nargs="*", type=str, default=None
        )
        parser.add_argument(
            "--attack_test_trigger_paths", nargs="+", type=str, default=None
        )
        parser.add_argument(
            "--attack_test_trigger_alphas", nargs="+", type=float, default=None
        )
        parser.add_argument(
            "--attack_test_mask_paths", nargs="*", type=str, default=None
        )
        parser.add_argument("--cover_rate", type=float, default=None)
        parser.add_argument(
            "--bd_yaml_path",
            type=str,
            default="./config/attack/adaptive_patch/default.yaml",
        )
        return parser

    def add_bd_yaml_to_args(self, args):
        defaults = {}
        if args.bd_yaml_path and os.path.isfile(args.bd_yaml_path):
            with open(args.bd_yaml_path, "r", encoding="utf-8") as file:
                defaults = yaml.safe_load(file) or {}
        elif args.bd_yaml_path:
            print(
                f"[AdaptivePatch] YAML not found: {args.bd_yaml_path}. "
                "Using command-line and built-in defaults."
            )

        defaults.update({k: v for k, v in vars(args).items() if v is not None})
        args.__dict__ = defaults

    def process_args(self, args):
        args = super().process_args(args)

        trigger_dir = getattr(args, "trigger_dir", None) or DEFAULT_TRIGGER_DIR
        trigger_dir = os.path.normpath(os.path.expanduser(trigger_dir))
        args.trigger_dir = trigger_dir

        train_paths, train_alphas = _resolve_trigger_group(
            explicit_paths=getattr(args, "attack_train_trigger_paths", None),
            trigger_names=getattr(args, "attack_train_trigger_names", None),
            trigger_dir=trigger_dir,
            alphas=getattr(args, "attack_train_trigger_alphas", None),
            alpha_field_name="attack_train_trigger_alphas",
        )
        test_paths, test_alphas = _resolve_trigger_group(
            explicit_paths=getattr(args, "attack_test_trigger_paths", None),
            trigger_names=getattr(args, "attack_test_trigger_names", None),
            trigger_dir=trigger_dir,
            alphas=getattr(args, "attack_test_trigger_alphas", None),
            alpha_field_name="attack_test_trigger_alphas",
        )

        args.attack_train_trigger_paths = train_paths
        args.attack_train_trigger_alphas = train_alphas
        args.attack_test_trigger_paths = test_paths
        args.attack_test_trigger_alphas = test_alphas

        print("[AdaptivePatch] Resolved training triggers:")
        for path, alpha in zip(train_paths, train_alphas):
            print(f"  - {os.path.basename(path)} (alpha={alpha:g}) -> {path}")
        print("[AdaptivePatch] Resolved test triggers:")
        for path, alpha in zip(test_paths, test_alphas):
            print(f"  - {os.path.basename(path)} (alpha={alpha:g}) -> {path}")

        return args

    def build_train_bd_transform(self, poison_indices, cover_indices):
        trigger_count = len(self.args.attack_train_trigger_paths)
        assignment = _balanced_trigger_assignment(
            poison_indices, cover_indices, trigger_count
        )
        return AdaptivePatchTransform(
            trigger_paths=self.args.attack_train_trigger_paths,
            alphas=self.args.attack_train_trigger_alphas,
            mask_paths=getattr(self.args, "attack_train_mask_paths", None),
            image_size_hw=self.args.img_size,
            index_to_trigger=assignment,
            compose_all=False,
        )

    def build_test_bd_transform(self):
        return AdaptivePatchTransform(
            trigger_paths=self.args.attack_test_trigger_paths,
            alphas=self.args.attack_test_trigger_alphas,
            mask_paths=getattr(self.args, "attack_test_mask_paths", None),
            image_size_hw=self.args.img_size,
            compose_all=True,
        )


if __name__ == "__main__":
    attack = AdaptivePatch()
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
