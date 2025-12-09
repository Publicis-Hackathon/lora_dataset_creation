import os
from contextlib import nullcontext
from typing import List, Tuple

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from sam3.eval.postprocessors import PostProcessImage
from sam3.model.utils.misc import copy_data_to_device
from sam3.train.data.collator import collate_fn_api as collate
from sam3.train.data.sam3_image_dataset import (
    Datapoint,
    FindQueryLoaded,
    InferenceMetadata,
)
from sam3.train.data.sam3_image_dataset import Image as SAMImage
from sam3.train.transforms.basic_for_api import (
    ComposeAPI,
    NormalizeAPI,
    RandomResizeAPI,
    ToTensorAPI,
)

from sam3 import build_sam3_image_model


class SAM3Segmenter:
    """A class derived from https://github.com/facebookresearch/sam3/blob/main/examples/sam3_image_batched_inference.ipynb
    for batched inference
    """

    def __init__(
        self,
        use_bfloat: bool = True,
        device: torch.device | None = None,
    ):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.use_bfloat = use_bfloat

        self._global_counter = 1

        self.model = self._build_model()
        self.transform = self._build_transform()
        self.postprocessor = self._build_postprocessor()

    def _build_model(self):
        model = build_sam3_image_model(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "sam3",
                "assets",
                "bpe_simple_vocab_16e6.txt.gz",
            )
        )
        model.eval()
        model.to(self.device)
        return model

    def _build_transform(self):
        return ComposeAPI(
            transforms=[
                RandomResizeAPI(
                    sizes=1008,
                    max_size=1008,
                    square=True,
                    consistent_transform=False,
                ),
                ToTensorAPI(),
                NormalizeAPI(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5],
                ),
            ]
        )

    def _build_postprocessor(self):
        return PostProcessImage(
            max_dets_per_img=1,  # 1 det per prompt
            iou_type="segm",
            use_original_sizes_box=True,
            use_original_sizes_mask=True,
            convert_mask_to_rle=False,
            detection_threshold=0.5,
            to_cpu=True,
        )

    # ---- Datapoint helpers -------------------------------------------------

    def create_empty_datapoint(self) -> Datapoint:
        return Datapoint(find_queries=[], images=[])

    def set_image(self, datapoint: Datapoint, pil_image: Image.Image):
        w, h = pil_image.size
        datapoint.images = [SAMImage(data=pil_image, objects=[], size=(h, w))]

    def add_text_prompt(self, datapoint: Datapoint, text_query: str) -> int:
        assert len(datapoint.images) == 1, "set image first"
        w, h = datapoint.images[0].size

        qid = self._global_counter
        query = FindQueryLoaded(
            query_text=text_query,
            image_id=0,
            object_ids_output=[],
            is_exhaustive=True,
            query_processing_order=0,
            inference_metadata=InferenceMetadata(
                coco_image_id=qid,
                original_image_id=qid,
                original_category_id=1,
                original_size=(w, h),
                object_id=0,
                frame_index=0,
            ),
        )

        datapoint.find_queries.append(query)
        self._global_counter += 1
        return qid

    # ---- Public API --------------------------------------------------------

    def segment(
        self,
        images: List[Image.Image],
        prompts: List[str],
    ) -> List[NDArray[np.bool_]]:
        if len(images) != len(prompts):
            raise ValueError("images and prompts must have the same length")

        datapoints: List[Datapoint] = []
        query_ids: List[int] = []
        original_sizes: List[Tuple[int, int]] = []

        for image, prompt in zip(images, prompts):
            dp = self.create_empty_datapoint()
            self.set_image(dp, image)
            qid = self.add_text_prompt(dp, prompt)

            datapoints.append(dp)
            query_ids.append(qid)
            original_sizes.append(image.size[::-1])  # (H, W)

        datapoints = [self.transform(dp) for dp in datapoints]

        batch = collate(datapoints, dict_key="dummy")["dummy"]
        batch = copy_data_to_device(batch, self.device, non_blocking=True)

        ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda" and self.use_bfloat
            else nullcontext()
        )

        with torch.inference_mode(), ctx:
            output = self.model(batch)

        processed = self.postprocessor.process_results(output, batch.find_metadatas)

        results: List[NDArray[np.bool_]] = []

        for qid, (H, W) in zip(query_ids, original_sizes):
            if qid not in processed:
                results.append(np.zeros((H, W), dtype=bool))
                continue

            res = processed[qid]
            if "masks" not in res:
                results.append(np.zeros((H, W), dtype=bool))
                continue

            mask_arr: NDArray[np.bool_] = res["masks"].numpy()
            if mask_arr.size == 0:
                results.append(np.zeros((H, W), dtype=bool))
            else:
                results.append(mask_arr[0, 0])

        return results
