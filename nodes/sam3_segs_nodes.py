"""
SAM3 Multi-Concept Segmentation to SEGS

This module provides nodes that integrate SAM3 with Impact Pack's SEGS format.
It enables multi-concept text-based segmentation with labeled SEGS output.
"""

import torch
import numpy as np
import gc
import logging
from collections import namedtuple
from typing import List, Tuple, Optional

import comfy.model_management

log = logging.getLogger(__name__)

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def dilate_masks(masks: torch.Tensor, dilation: int) -> torch.Tensor:
    """
    Dilate or erode binary masks.

    Args:
        masks: torch.Tensor [N, H, W] binary masks
        dilation: Number of pixels to dilate (positive) or erode (negative)

    Returns:
        Dilated/eroded masks with same shape as input
    """
    if dilation == 0:
        return masks

    if not HAS_CV2:
        return masks

    masks_np = masks.cpu().numpy()
    result = []

    for idx, mask in enumerate(masks_np):
        # Squeeze to ensure 2D, skip empty masks
        mask = np.squeeze(mask)

        if mask.ndim != 2:
            continue

        if mask.size == 0:
            continue

        mask_uint8 = (mask * 255).astype(np.uint8)

        if dilation > 0:
            # Dilate (expand)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (dilation * 2 + 1, dilation * 2 + 1)
            )
            dilated = cv2.dilate(mask_uint8, kernel, iterations=1)
        else:
            # Erode (shrink)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT, (abs(dilation) * 2 + 1, abs(dilation) * 2 + 1)
            )
            dilated = cv2.erode(mask_uint8, kernel, iterations=1)

        result.append(dilated.astype(np.float32) / 255.0)

    if not result:
        return masks

    return torch.from_numpy(np.stack(result)).to(masks.device)


from .utils import (
    comfy_image_to_pil,
    pil_to_comfy_image,
    masks_to_comfy_mask,
    tensor_to_list,
)


# Try to import SEG from Impact Pack, fall back to local definition if not available
try:
    from impact.core import SEG
except ImportError:
    # Impact Pack not available, define locally
    SEG = namedtuple(
        "SEG",
        [
            "cropped_image",
            "cropped_mask",
            "confidence",
            "crop_region",
            "bbox",
            "label",
            "control_net_wrapper",
        ],
        defaults=[None],
    )

# Local make_crop_region implementation with two-mode support
# We use our own implementation instead of Impact Pack's to support dual mode


def normalize_region(limit, startp, size):
    """
    Normalize a crop region to fit within image bounds.

    If the region exceeds the bounds, shift it and potentially reduce size.

    Args:
        limit: Image dimension (width or height)
        startp: Starting position
        size: Desired size

    Returns:
        (new_startp, new_endp) - normalized start and end positions
    """
    if startp < 0:
        # Would extend beyond left/top edge
        new_endp = min(limit, size)
        new_startp = 0
    elif startp + size > limit:
        # Would extend beyond right/bottom edge
        new_startp = max(0, limit - size)
        new_endp = limit
    else:
        # Fits within bounds
        new_startp = startp
        new_endp = min(limit, startp + size)

    return int(new_startp), int(new_endp)


def make_crop_region(w, h, bbox, crop_factor, crop_min_size=None, round_to=0):
    """
    Create a crop region around a bounding box.

    Two modes:
    - Factor mode (crop_factor < 20.0): Multiply bbox dimensions by crop_factor
    - Pixel guided mode (crop_factor >= 20.0): Crop to make longer edge = crop_factor pixels

    Args:
        w: Image width
        h: Image height
        bbox: Bounding box [x1, y1, x2, y2]
        crop_factor: Expansion factor (< 20.0) or guided size in pixels (>= 20.0)
        crop_min_size: Minimum crop size (optional)
        round_to: Round crop dimensions to multiple of this value

    Returns:
        [new_x1, new_y1, new_x2, new_y2]
    """
    x1, y1, x2, y2 = bbox
    bbox_w = x2 - x1
    bbox_h = y2 - y1

    if crop_factor < 20.0:
        # Factor mode
        crop_w = bbox_w * crop_factor
        crop_h = bbox_h * crop_factor
    else:
        # Pixel guided mode - extend until longer edge = guided_size
        guided_size = int(crop_factor)
        longest_edge = max(bbox_w, bbox_h)

        if longest_edge >= guided_size:
            # Bbox is already larger than guided size
            crop_w = bbox_w
            crop_h = bbox_h
        else:
            # Scale bbox so longest edge = guided_size
            scale = guided_size / longest_edge
            crop_w = bbox_w * scale
            crop_h = bbox_h * scale

    if crop_min_size is not None:
        crop_w = max(crop_min_size, crop_w)
        crop_h = max(crop_min_size, crop_h)

    if round_to > 0:
        crop_w = int(np.ceil(crop_w / round_to) * round_to)
        crop_h = int(np.ceil(crop_h / round_to) * round_to)

    # Center the crop region around the bbox center
    kernel_x = x1 + bbox_w / 2
    kernel_y = y1 + bbox_h / 2

    new_x1 = int(kernel_x - crop_w / 2)
    new_y1 = int(kernel_y - crop_h / 2)

    # Normalize regions to fit within image bounds (allows asymmetric crops)
    new_x1, new_x2 = normalize_region(w, new_x1, crop_w)
    new_y1, new_y2 = normalize_region(h, new_y1, crop_h)

    log.info(
        f"[SAM3] crop_factor={crop_factor:.1f}, bbox=({bbox_w:.0f}x{bbox_h:.0f}) -> "
        f"crop=({new_x2-new_x1}x{new_y2-new_y1}) at ({new_x1},{new_y1},{new_x2},{new_y2})"
    )

    return [new_x1, new_y1, new_x2, new_y2]


def deduplicate_masks_by_iou(
    masks: torch.Tensor,
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: List[str],
    iou_threshold: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """
    Merge overlapping masks based on IoU threshold.

    For masks with IoU > threshold, merges them into a single mask (union).
    Keeps the higher confidence score and label. Merges recursively until
    no more overlaps above threshold exist.

    Args:
        masks: torch.Tensor [N, H, W] binary masks
        boxes: torch.Tensor [N, 4] bounding boxes
        scores: torch.Tensor [N] confidence scores
        labels: List[str] label for each mask
        iou_threshold: IoU threshold for merging (0.0 = no merge)

    Returns:
        Tuple of (filtered_masks, filtered_boxes, filtered_scores, filtered_labels)
    """
    if iou_threshold <= 0.0 or len(masks) <= 1:
        return masks, boxes, scores, labels

    masks_np = masks.cpu().numpy()
    boxes_np = boxes.cpu().numpy()
    scores_np = scores.cpu().numpy()

    # Build merge groups using union-find
    parent = list(range(len(masks_np)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def merge_find(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py

    # Find all overlapping pairs
    for i in range(len(masks_np)):
        for j in range(i + 1, len(masks_np)):
            mask_i = masks_np[i].astype(bool)
            mask_j = masks_np[j].astype(bool)

            intersection = np.logical_and(mask_i, mask_j).sum()
            mask_union = np.logical_or(mask_i, mask_j).sum()

            if mask_union == 0:
                iou = 0.0
            else:
                iou = intersection / mask_union

            if iou > iou_threshold:
                merge_find(i, j)

    # Group by root
    groups = {}
    for i in range(len(masks_np)):
        root = find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(i)

    # If no merges needed, return original
    if len(groups) == len(masks_np):
        return masks, boxes, scores, labels

    # Merge each group
    merged_masks = []
    merged_boxes = []
    merged_scores = []
    merged_labels = []

    for group in groups.values():
        if len(group) == 1:
            # No merge needed
            idx = group[0]
            merged_masks.append(masks_np[idx])
            merged_boxes.append(boxes_np[idx])
            merged_scores.append(scores_np[idx])
            merged_labels.append(labels[idx])
        else:
            # Merge: take union of masks, expand bbox, keep best score/label
            group_masks = [masks_np[i] for i in group]
            group_boxes = [boxes_np[i] for i in group]
            group_scores = [scores_np[i] for i in group]
            group_labels = [labels[i] for i in group]

            # Union of masks
            merged_mask = np.any(group_masks, axis=0).astype(np.float32)

            # Expanded bbox (min x1, min y1, max x2, max y2)
            merged_box = [
                min(b[0] for b in group_boxes),
                min(b[1] for b in group_boxes),
                max(b[2] for b in group_boxes),
                max(b[3] for b in group_boxes),
            ]

            # Keep highest score
            best_idx = int(np.argmax(group_scores))
            best_score = group_scores[best_idx]
            best_label = group_labels[best_idx]

            merged_masks.append(merged_mask)
            merged_boxes.append(merged_box)
            merged_scores.append(best_score)
            merged_labels.append(best_label)

    # Convert back to tensors
    result_masks = torch.from_numpy(np.stack(merged_masks)).to(masks.device)
    result_boxes = torch.from_numpy(np.stack(merged_boxes)).float().to(boxes.device)
    result_scores = torch.from_numpy(np.stack(merged_scores)).float().to(scores.device)

    return result_masks, result_boxes, result_scores, merged_labels


def masks_and_boxes_to_segs(
    masks: torch.Tensor,
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: List[str],
    image_shape: Tuple[int, int],
    crop_factor: float = 3.0,
    drop_size: int = 10,
    bbox_fill: bool = False,
    round_to: int = 0,
) -> Tuple:
    """
    Convert SAM3 masks and boxes to SEGS format.

    Args:
        masks: torch.Tensor [N, H, W] binary masks
        boxes: torch.Tensor [N, 4] bounding boxes in [x1, y1, x2, y2]
        scores: torch.Tensor [N] confidence scores
        labels: List[str] label for each mask
        image_shape: Tuple[int, int] (height, width) of original image
        crop_factor: Expansion factor for crop region
        drop_size: Minimum size to keep a segment
        bbox_fill: Fill bounding box in mask
        round_to: Round crop dimensions to multiple of this value

    Returns:
        SEGS tuple: (shape, items) where shape is (h, w) and items is list of SEG
    """
    h, w = image_shape
    seg_items = []

    masks_np = masks.cpu().numpy()
    boxes_np = boxes.cpu().numpy()
    scores_np = scores.cpu().numpy()

    for i, (mask, box, score, label) in enumerate(
        zip(masks_np, boxes_np, scores_np, labels)
    ):
        # Get bbox coordinates
        x1, y1, x2, y2 = box

        # Skip if too small
        if (x2 - x1) < drop_size or (y2 - y1) < drop_size:
            log.info(f"[SAM3] Filtered '{label}': bbox size {int(x2-x1)}x{int(y2-y1)} < drop_size {drop_size}")
            continue

        # Ensure mask is 2D (H, W) - squeeze any extra dimensions
        mask = np.squeeze(mask)

        # Create crop region
        crop_region = make_crop_region(w, h, box, crop_factor, None, round_to)

        # Extract cropped mask
        cx1, cy1, cx2, cy2 = crop_region
        cropped_mask = mask[cy1:cy2, cx1:cx2].copy()

        # Apply bbox fill if requested
        if bbox_fill:
            cropped_mask[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = 1.0

        # Create SEG item
        seg_item = SEG(
            cropped_image=None,  # No default image by default
            cropped_mask=cropped_mask.astype(np.float32),
            confidence=float(score),
            crop_region=tuple(crop_region),
            bbox=tuple(map(int, box)),
            label=label,
            control_net_wrapper=None,
        )
        seg_items.append(seg_item)

    return ((h, w), seg_items)


class SAM3MultiConceptGroundingSEGS:
    """
    Multi-concept text-based segmentation node that outputs SEGS.

    This node takes comma-separated text concepts (e.g., "cat,dog,person")
    and detects all matching objects in the image. Each detection is labeled
    with its corresponding concept and scored with confidence.

    The output SEGS can be used with Impact Pack's processing nodes like
    SEGSDetailer, SEGSFilter, SEGSPaste, etc.

    Example:
        concepts: "cat,dog,person"
        -> Returns SEGS with labeled segments for all cats, dogs, and persons found
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sam3_model": (
                    "SAM3_MODEL",
                    {"tooltip": "SAM3 model loaded from LoadSAM3Model node"},
                ),
                "image": (
                    "IMAGE",
                    {"tooltip": "Input image to perform segmentation on"},
                ),
                "concepts": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Comma-separated concepts to detect (e.g., 'cat,dog,person')",
                    },
                ),
                "confidence_threshold": (
                    "FLOAT",
                    {
                        "default": 0.3,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Minimum confidence score to keep detections",
                    },
                ),
                "crop_factor": (
                    "FLOAT",
                    {
                        "default": 3.0,
                        "min": 1.0,
                        "max": 4096.0,
                        "step": 0.1,
                        "tooltip": "Crop size: <20.0 = factor mode (multiply bbox), >=20.0 = pixel mode (longer edge size)",
                    },
                ),
                "drop_size": (
                    "INT",
                    {
                        "default": 10,
                        "min": 1,
                        "max": 4096,
                        "step": 1,
                        "tooltip": "Minimum size (pixels) to keep a detection",
                    },
                ),
            },
            "optional": {
                "max_detections_per_concept": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 100,
                        "step": 1,
                        "tooltip": "Maximum detections per concept (-1 for all)",
                    },
                ),
                "mask_expansion": (
                    "INT",
                    {
                        "default": 0,
                        "min": -100,
                        "max": 100,
                        "step": 1,
                        "tooltip": "Expand/shrink masks by N pixels (positive=expand, negative=shrink)",
                    },
                ),
                "dedup_threshold": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "IoU threshold for removing duplicate masks (0.0 = no deduplication)",
                    },
                ),
                "bbox_fill": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Fill bounding box area in mask (useful for detail processing)",
                    },
                ),
                "round_to": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 64,
                        "step": 1,
                        "tooltip": "Round crop dimensions to multiple of this value (0 = no rounding)",
                    },
                ),
                "offload_model": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Move model to CPU after segmentation to free VRAM",
                    },
                ),
            },
        }

    RETURN_TYPES = ("SEGS",)
    RETURN_NAMES = ("segs",)
    FUNCTION = "segment"
    CATEGORY = "SAM3/SEGS"

    def segment(
        self,
        sam3_model,
        image,
        concepts: str,
        confidence_threshold: float = 0.2,
        crop_factor: float = 3.0,
        drop_size: int = 10,
        max_detections_per_concept: int = -1,
        mask_expansion: int = 0,
        dedup_threshold: float = 0.0,
        bbox_fill: bool = False,
        round_to: int = 0,
        offload_model: bool = False,
    ):
        """
        Perform multi-concept text-based segmentation.

        Args:
            sam3_model: SAM3ModelPatcher from LoadSAM3Model node
            image: ComfyUI image tensor [B, H, W, C]
            concepts: Comma-separated text concepts
            confidence_threshold: Minimum confidence for detections
            crop_factor: Crop region expansion factor
            drop_size: Minimum size to keep detections
            max_detections_per_concept: Max detections per concept (-1 for all)
            mask_expansion: Expand/shrink masks by N pixels (positive=expand)
            dedup_threshold: IoU threshold for deduplication (0.0 = no dedup)
            bbox_fill: Whether to fill bbox in mask
            round_to: Round crop dimensions to multiple of this value
            offload_model: Whether to offload model to CPU after

        Returns:
            Tuple of (SEGS,)
        """
        # Parse concepts
        concepts_list = [c.strip() for c in concepts.split(",") if c.strip()]

        log.info(f"[SAM3 MultiConcept] Processing concepts: {concepts_list}")

        if not concepts_list:
            pil_image = comfy_image_to_pil(image)
            img_h, img_w = pil_image.size[1], pil_image.size[0]
            return (((img_h, img_w), []),)

        # Load model to GPU
        comfy.model_management.load_models_gpu([sam3_model])

        processor = sam3_model.processor
        device = sam3_model.sam3_wrapper.device

        # Sync processor device
        if hasattr(processor, "sync_device_with_model"):
            processor.sync_device_with_model()
        elif hasattr(processor, "device") and str(processor.device) != str(device):
            processor.device = str(device)

        # Convert image
        pil_image = comfy_image_to_pil(image)
        img_w, img_h = pil_image.size

        # Set confidence threshold
        processor.set_confidence_threshold(confidence_threshold)

        # Set image once (extracts backbone features - expensive operation)
        base_state = processor.set_image(pil_image)

        # Collect all detections across concepts
        all_masks = []
        all_boxes = []
        all_scores = []
        all_labels = []

        for concept in concepts_list:
            # Create a fresh copy of base state for each concept
            state = dict(base_state) if isinstance(base_state, dict) else base_state

            # Add text prompt
            state = processor.set_text_prompt(concept, state)

            # Extract results
            masks = state.get("masks", None)
            boxes = state.get("boxes", None)
            scores = state.get("scores", None)

            # Clean up state
            del state
            gc.collect()

            if masks is None or len(masks) == 0:
                log.info(f"[SAM3 MultiConcept] '{concept}': no detections (threshold: {confidence_threshold})")
                continue

            # Sort by score and limit if needed
            if scores is not None and len(scores) > 0:
                sorted_indices = torch.argsort(scores, descending=True)
                masks = masks[sorted_indices]
                boxes = boxes[sorted_indices] if boxes is not None else None
                scores = scores[sorted_indices]

                if (
                    max_detections_per_concept > 0
                    and len(masks) > max_detections_per_concept
                ):
                    masks = masks[:max_detections_per_concept]
                    boxes = (
                        boxes[:max_detections_per_concept]
                        if boxes is not None
                        else None
                    )
                    scores = scores[:max_detections_per_concept]

            # Add to collections
            all_masks.append(masks)
            if boxes is not None:
                all_boxes.append(boxes)
            if scores is not None:
                all_scores.append(scores)
            all_labels.extend([concept] * len(masks))

            # Log result for this concept
            log.info(f"[SAM3 MultiConcept] '{concept}': {len(masks)} detections")

        # Clean up base state
        del base_state

        # Combine all detections
        if not all_masks:
            if offload_model:
                sam3_model.unpatch_model()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return (((img_h, img_w), []),)

        combined_masks = torch.cat(all_masks, dim=0)
        combined_boxes = torch.cat(all_boxes, dim=0) if all_boxes else None
        combined_scores = torch.cat(all_scores, dim=0) if all_scores else None

        # Apply mask expansion/erosion
        if mask_expansion != 0:
            combined_masks = dilate_masks(combined_masks, mask_expansion)

        # Apply deduplication by IoU (merge overlapping masks)
        if dedup_threshold > 0.0:
            before_count = len(combined_masks)
            (combined_masks, combined_boxes, combined_scores, all_labels) = (
                deduplicate_masks_by_iou(
                    combined_masks, combined_boxes, combined_scores, all_labels, dedup_threshold
                )
            )
            after_count = len(combined_masks)
            log.info(f"[SAM3 MultiConcept] Merge: {before_count} -> {after_count} masks (IoU threshold: {dedup_threshold})")

        # Convert to SEGS
        segs = masks_and_boxes_to_segs(
            combined_masks,
            combined_boxes,
            combined_scores,
            all_labels,
            (img_h, img_w),
            crop_factor,
            drop_size,
            bbox_fill,
            round_to,
        )

        log.info(f"[SAM3 MultiConcept] Final: {len(segs[1])} SEGS")

        # Offload model if requested
        if offload_model:
            sam3_model.unpatch_model()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return (segs,)


class SAM3GroundingToSEGS:
    """
    Convert SAM3Grounding output to SEGS format.

    This node takes the outputs from SAM3Grounding (masks, boxes, scores)
    and converts them to Impact Pack's SEGS format. Useful when you want
    to use SAM3's text grounding with Impact Pack's processing pipeline.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "masks": ("MASK", {"tooltip": "Masks from SAM3Grounding node"}),
                "boxes": (
                    "STRING",
                    {"tooltip": "JSON boxes string from SAM3Grounding node"},
                ),
                "scores": (
                    "STRING",
                    {"tooltip": "JSON scores string from SAM3Grounding node"},
                ),
                "label": (
                    "STRING",
                    {"default": "object", "tooltip": "Label to assign to all segments"},
                ),
                "crop_factor": (
                    "FLOAT",
                    {
                        "default": 3.0,
                        "min": 1.0,
                        "max": 4096.0,
                        "step": 0.1,
                        "tooltip": "Crop size: <20.0 = factor mode (multiply bbox), >=20.0 = pixel mode (longer edge size)",
                    },
                ),
                "drop_size": (
                    "INT",
                    {
                        "default": 10,
                        "min": 1,
                        "max": 4096,
                        "step": 1,
                        "tooltip": "Minimum size to keep a segment",
                    },
                ),
            },
            "optional": {
                "mask_expansion": (
                    "INT",
                    {
                        "default": 0,
                        "min": -100,
                        "max": 100,
                        "step": 1,
                        "tooltip": "Expand/shrink masks by N pixels (positive=expand, negative=shrink)",
                    },
                ),
                "dedup_threshold": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "IoU threshold for removing duplicate masks (0.0 = no deduplication)",
                    },
                ),
                "bbox_fill": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Fill bounding box area in mask"},
                ),
                "round_to": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 64,
                        "step": 1,
                        "tooltip": "Round crop dimensions to multiple of this value",
                    },
                ),
                "image": (
                    "IMAGE",
                    {
                        "tooltip": "Optional image to get dimensions from (if masks don't have image info)"
                    },
                ),
            },
        }

    RETURN_TYPES = ("SEGS",)
    RETURN_NAMES = ("segs",)
    FUNCTION = "convert"
    CATEGORY = "SAM3/SEGS"

    def convert(
        self,
        masks,
        boxes,
        scores,
        label: str = "object",
        crop_factor: float = 3.0,
        drop_size: int = 10,
        mask_expansion: int = 0,
        dedup_threshold: float = 0.0,
        bbox_fill: bool = False,
        round_to: int = 0,
        image=None,
    ):
        """
        Convert SAM3Grounding outputs to SEGS.

        Args:
            masks: Mask tensor from SAM3Grounding
            boxes: JSON string of boxes
            scores: JSON string of scores
            label: Label to assign to segments
            crop_factor: Crop region expansion factor
            drop_size: Minimum size to keep
            mask_expansion: Expand/shrink masks by N pixels
            dedup_threshold: IoU threshold for deduplication
            bbox_fill: Fill bbox in mask
            round_to: Round crop dimensions
            image: Optional image for dimensions

        Returns:
            SEGS tuple
        """
        import json

        # Parse JSON strings
        boxes_list = json.loads(boxes) if boxes else []
        scores_list = json.loads(scores) if scores else []

        # Get image shape
        if image is not None:
            _, img_h, img_w, _ = image.shape
        elif masks is not None and masks.dim() >= 3:
            _, img_h, img_w = masks.shape[-3:]
        else:
            raise ValueError("Cannot determine image shape - provide image parameter")

        # Convert to tensors
        boxes_tensor = (
            torch.tensor(boxes_list, dtype=torch.float32)
            if boxes_list
            else torch.zeros(0, 4)
        )
        scores_tensor = (
            torch.tensor(scores_list, dtype=torch.float32)
            if scores_list
            else torch.zeros(0)
        )

        # Create labels list
        labels = [label] * len(boxes_list)

        # Apply mask expansion/erosion
        if mask_expansion != 0:
            masks = dilate_masks(masks, mask_expansion)

        # Apply deduplication by IoU
        if dedup_threshold > 0.0:
            masks, boxes_tensor, scores_tensor, labels = deduplicate_masks_by_iou(
                masks, boxes_tensor, scores_tensor, labels, dedup_threshold
            )

        # Convert to SEGS
        segs = masks_and_boxes_to_segs(
            masks,
            boxes_tensor,
            scores_tensor,
            labels,
            (img_h, img_w),
            crop_factor,
            drop_size,
            bbox_fill,
            round_to,
        )

        return (segs,)


# Register the nodes
NODE_CLASS_MAPPINGS = {
    "SAM3MultiConceptGroundingSEGS": SAM3MultiConceptGroundingSEGS,
    "SAM3GroundingToSEGS": SAM3GroundingToSEGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SAM3MultiConceptGroundingSEGS": "SAM3 Multi-Concept to SEGS",
    "SAM3GroundingToSEGS": "SAM3 Grounding to SEGS",
}
