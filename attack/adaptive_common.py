"""Shared BackdoorBench integration for adaptive attacks with cover samples."""

import logging
import os
from copy import deepcopy
from typing import Iterable, Tuple

import numpy as np
import torch

from utils.aggregate_block.bd_attack_generate import bd_attack_label_trans_generate
from utils.backdoor_generate_poison_index import generate_poison_index_from_label_transform
from utils.bd_dataset_v2 import prepro_cls_DatasetBD_v2, dataset_wrapper_with_transform


class AdaptiveCoverAttackMixin:
    """Stage-1 dataset construction shared by adaptive_blend and adaptive_patch.

    A poison sample receives a trigger and a transformed label. A cover sample
    receives a trigger but keeps its original label. Both are stored as modified
    samples in BackdoorBench's preprocessed backdoor dataset.
    """

    def build_train_bd_transform(
        self, poison_indices: np.ndarray, cover_indices: np.ndarray
    ):
        raise NotImplementedError

    def build_test_bd_transform(self):
        raise NotImplementedError

    @staticmethod
    def _read_raw_sample(dataset, index: int) -> Tuple[object, int]:
        sample = dataset[index]
        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            raise TypeError(
                "The clean dataset must return at least (image, label). "
                f"Got {type(sample)!r} at index {index}."
            )
        return sample[0], int(sample[1])

    @staticmethod
    def _indicator(length: int, indices: Iterable[int]) -> np.ndarray:
        result = np.zeros(length, dtype=np.int64)
        indices = np.asarray(list(indices), dtype=np.int64)
        if len(indices) > 0:
            result[indices] = 1
        return result

    def _sample_cover_indices(
        self, dataset_length: int, poison_indices: np.ndarray
    ) -> np.ndarray:
        cover_rate = float(getattr(self.args, "cover_rate", 0.0))
        if not 0.0 <= cover_rate <= 1.0:
            raise ValueError(f"cover_rate must be in [0, 1], got {cover_rate}")

        num_cover = int(dataset_length * cover_rate)
        if num_cover == 0:
            return np.empty(0, dtype=np.int64)

        remaining = np.setdiff1d(
            np.arange(dataset_length, dtype=np.int64),
            poison_indices,
            assume_unique=False,
        )
        if num_cover > len(remaining):
            logging.warning(
                "Requested %d cover samples but only %d non-poison samples remain; "
                "using all remaining samples.",
                num_cover,
                len(remaining),
            )
            num_cover = len(remaining)

        return np.sort(
            np.random.choice(remaining, size=num_cover, replace=False).astype(np.int64)
        )

    def stage1_non_training_data_prepare(self):
        logging.info("stage1 start: adaptive attack with cover samples")
        args = self.args

        (
            train_dataset_without_transform,
            train_img_transform,
            train_label_transform,
            test_dataset_without_transform,
            test_img_transform,
            test_label_transform,
            clean_train_dataset_with_transform,
            clean_train_dataset_targets,
            clean_test_dataset_with_transform,
            clean_test_dataset_targets,
        ) = self.benign_prepare()

        bd_label_transform = bd_attack_label_trans_generate(args)

        train_poison_indicator = generate_poison_index_from_label_transform(
            clean_train_dataset_targets,
            label_transform=bd_label_transform,
            train=True,
            pratio=args.pratio if "pratio" in args.__dict__ else None,
            p_num=args.p_num if "p_num" in args.__dict__ else None,
        ).astype(np.int64)
        poison_indices = np.where(train_poison_indicator == 1)[0].astype(np.int64)
        cover_indices = self._sample_cover_indices(
            len(train_dataset_without_transform), poison_indices
        )

        train_bd_img_transform = self.build_train_bd_transform(
            poison_indices=poison_indices,
            cover_indices=cover_indices,
        )
        test_bd_img_transform = self.build_test_bd_transform()

        # Build the training set manually because poison and cover samples use
        # different label rules although both have modified images.
        bd_train_dataset = prepro_cls_DatasetBD_v2(
            deepcopy(train_dataset_without_transform),
            poison_indicator=np.zeros(
                len(train_dataset_without_transform), dtype=np.int64
            ),
            save_folder_path=os.path.join(args.save_path, "bd_train_dataset"),
        )

        for index in poison_indices:
            image, original_label = self._read_raw_sample(
                train_dataset_without_transform, int(index)
            )
            bd_image = train_bd_img_transform(
                image, target=original_label, image_serial_id=int(index)
            )
            bd_label = int(bd_label_transform(original_label))
            bd_train_dataset.set_one_bd_sample(
                int(index), bd_image, bd_label, original_label
            )

        for index in cover_indices:
            image, original_label = self._read_raw_sample(
                train_dataset_without_transform, int(index)
            )
            cover_image = train_bd_img_transform(
                image, target=original_label, image_serial_id=int(index)
            )
            bd_train_dataset.set_one_bd_sample(
                int(index), cover_image, original_label, original_label
            )

        bd_train_dataset_with_transform = dataset_wrapper_with_transform(
            bd_train_dataset,
            train_img_transform,
            train_label_transform,
        )

        # Keep the standard poison-index file for compatibility, and save cover
        # and all-modified indicators separately for analysis/reproducibility.
        cover_indicator = self._indicator(
            len(train_dataset_without_transform), cover_indices
        )
        modified_indicator = np.maximum(train_poison_indicator, cover_indicator)
        torch.save(
            train_poison_indicator,
            os.path.join(args.save_path, "train_poison_index_list.pickle"),
        )
        torch.save(
            cover_indicator,
            os.path.join(args.save_path, "train_cover_index_list.pickle"),
        )
        torch.save(
            modified_indicator,
            os.path.join(args.save_path, "train_modified_index_list.pickle"),
        )
        logging.info(
            "adaptive train set: poison=%d, cover=%d, modified=%d",
            len(poison_indices),
            len(cover_indices),
            int(modified_indicator.sum()),
        )

        test_poison_indicator = generate_poison_index_from_label_transform(
            clean_test_dataset_targets,
            label_transform=bd_label_transform,
            train=False,
        ).astype(np.int64)

        bd_test_dataset = prepro_cls_DatasetBD_v2(
            deepcopy(test_dataset_without_transform),
            poison_indicator=test_poison_indicator,
            bd_image_pre_transform=test_bd_img_transform,
            bd_label_pre_transform=bd_label_transform,
            save_folder_path=os.path.join(args.save_path, "bd_test_dataset"),
        )
        bd_test_dataset.subset(np.where(test_poison_indicator == 1)[0])
        bd_test_dataset_with_transform = dataset_wrapper_with_transform(
            bd_test_dataset,
            test_img_transform,
            test_label_transform,
        )

        self.stage1_results = (
            clean_train_dataset_with_transform,
            clean_test_dataset_with_transform,
            bd_train_dataset_with_transform,
            bd_test_dataset_with_transform,
        )
