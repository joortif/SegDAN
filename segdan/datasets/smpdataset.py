from segdan.datasets.semantic_segmentation_dataset import SemanticSegmentationDataset

import numpy as np


class SMPDataset(SemanticSegmentationDataset):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __getitem__(self, i):
        image, mask = super()._get_raw(i)

        if image.ndim != 3:
            raise ValueError(
                f"Expected HWC image, got shape {image.shape}"
            )

        image = np.moveaxis(image, -1, 0)
        image = np.ascontiguousarray(image)

        return image, mask