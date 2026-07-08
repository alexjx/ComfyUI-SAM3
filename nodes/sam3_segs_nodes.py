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
                cv2.MORPH_ELLIPSE, (dilation * 2 + 1, dilation * 2 + 1)
            )
            dilated = cv2.dilate(mask_uint8, kernel, iterations=1)
        else:
            # Erode (shrink)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (abs(dilation) * 2 + 1, abs(dilation) * 2 + 1)
            )
            dilated = cv2.erode(mask_uint8, kernel, iterations=1)

        result.append(dilated.astype(np.float32) / 255.0)

    if not result:
        return masks

    return torch.from_numpy(np.stack(result)).to(masks.device)


def crop_ratio_to_pixels(expansion: float, crop_region: List[int]) -> int:
    """Convert a signed crop ratio to a signed pixel radius."""
    cx1, cy1, cx2, cy2 = crop_region
    crop_w = max(0, cx2 - cx1)
    crop_h = max(0, cy2 - cy1)
    crop_size = min(crop_w, crop_h)
    pixels = int(round(abs(expansion) * crop_size))
    return pixels if expansion > 0 else -pixels


def dilate_masks_by_crop_ratio(
    masks: torch.Tensor, expansion: float, crop_regions: List[List[int]]
) -> torch.Tensor:
    """
    Dilate or erode each mask by a ratio of its crop's shorter edge.
    """
    if expansion == 0:
        return masks

    result = []
    for mask, crop_region in zip(masks, crop_regions):
        dilation = crop_ratio_to_pixels(expansion, crop_region)
        if dilation == 0:
            result.append(torch.squeeze(mask))
        else:
            result.append(dilate_masks(mask.unsqueeze(0), dilation)[0])

    if not result:
        return masks

    return torch.stack(result, dim=0).to(masks.device)


def parse_concepts(concepts: str) -> List[str]:
    """Parse a comma-separated prompt list."""
    return [concept.strip() for concept in concepts.split(",") if concept.strip()]


def empty_segs(image_shape: Tuple[int, int]) -> Tuple:
    """Create an empty SEGS value for an image shape."""
    return (image_shape, [])


def bbox_from_mask(mask: torch.Tensor) -> Optional[torch.Tensor]:
    """Calculate a bbox from a full-image mask."""
    mask_np = torch.squeeze(mask).detach().cpu().numpy()
    rows = np.any(mask_np > 0.5, axis=1)
    cols = np.any(mask_np > 0.5, axis=0)
    if not np.any(rows) or not np.any(cols):
        return None

    y_indices = np.where(rows)[0]
    x_indices = np.where(cols)[0]
    return torch.tensor(
        [x_indices[0], y_indices[0], x_indices[-1] + 1, y_indices[-1] + 1],
        dtype=torch.float32,
    )


def make_debug_seg(
    mask: torch.Tensor,
    box,
    score,
    label: str,
    crop_region: List[int],
):
    """Create a SEG using an already-known crop region."""
    mask_np = torch.squeeze(mask).detach().cpu().numpy()
    cx1, cy1, cx2, cy2 = crop_region
    cropped_mask = mask_np[cy1:cy2, cx1:cx2].copy()
    score_value = float(score.detach().cpu().item()) if isinstance(score, torch.Tensor) else float(score)

    return SEG(
        cropped_image=None,
        cropped_mask=cropped_mask.astype(np.float32),
        confidence=score_value,
        crop_region=tuple(map(int, crop_region)),
        bbox=tuple(map(int, box)),
        label=label,
        control_net_wrapper=None,
    )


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


def make_crop_region_v2(
    w,
    h,
    bbox,
    crop_context,
    min_factor=0.0,
    round_to=0,
):
    """
    Create an adaptive crop region around a bounding box.

    The crop grows from the bbox toward the full image based on the amount of
    unused image context, then optionally applies a minimum size floor.

    Args:
        w: Image width
        h: Image height
        bbox: Bounding box [x1, y1, x2, y2]
        crop_context: Context blend in the range [0.0, 1.0]
        min_factor: Optional minimum crop multiplier per axis (0.0 disables)
        round_to: Round crop dimensions to multiple of this value

    Returns:
        [new_x1, new_y1, new_x2, new_y2]
    """
    x1, y1, x2, y2 = bbox
    bbox_w = x2 - x1
    bbox_h = y2 - y1

    occupancy = max(bbox_w / w, bbox_h / h)
    occupancy = min(max(occupancy, 0.0), 1.0)
    adaptive = 1.0 - occupancy

    crop_w = bbox_w + (w - bbox_w) * crop_context * adaptive
    crop_h = bbox_h + (h - bbox_h) * crop_context * adaptive
    crop_w = max(crop_w, bbox_w)
    crop_h = max(crop_h, bbox_h)

    if min_factor > 0.0:
        crop_w = max(crop_w, bbox_w * min_factor)
        crop_h = max(crop_h, bbox_h * min_factor)

    if round_to > 0:
        crop_w = int(np.ceil(crop_w / round_to) * round_to)
        crop_h = int(np.ceil(crop_h / round_to) * round_to)

    kernel_x = x1 + bbox_w / 2
    kernel_y = y1 + bbox_h / 2

    new_x1 = int(kernel_x - crop_w / 2)
    new_y1 = int(kernel_y - crop_h / 2)

    new_x1, new_x2 = normalize_region(w, new_x1, crop_w)
    new_y1, new_y2 = normalize_region(h, new_y1, crop_h)

    log.info(
        f"[SAM3 V2] crop_context={crop_context:.2f}, min_factor={min_factor:.2f}, "
        f"bbox=({bbox_w:.0f}x{bbox_h:.0f}) -> crop=({new_x2-new_x1}x{new_y2-new_y1}) "
        f"at ({new_x1},{new_y1},{new_x2},{new_y2})"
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


def masks_and_boxes_to_segs_v2(
    masks: torch.Tensor,
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: List[str],
    image_shape: Tuple[int, int],
    crop_context: float = 0.5,
    min_factor: float = 0.0,
    drop_size: int = 10,
    bbox_fill: bool = False,
    round_to: int = 0,
) -> Tuple:
    """
    Convert SAM3 masks and boxes to SEGS format using adaptive crop context.

    Args:
        masks: torch.Tensor [N, H, W] binary masks
        boxes: torch.Tensor [N, 4] bounding boxes in [x1, y1, x2, y2]
        scores: torch.Tensor [N] confidence scores
        labels: List[str] label for each mask
        image_shape: Tuple[int, int] (height, width) of original image
        crop_context: Context blend in the range [0.0, 1.0]
        min_factor: Optional minimum crop multiplier per axis (0.0 disables)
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
        x1, y1, x2, y2 = box

        if (x2 - x1) < drop_size or (y2 - y1) < drop_size:
            log.info(
                f"[SAM3 V2] Filtered '{label}': bbox size {int(x2-x1)}x{int(y2-y1)} < drop_size {drop_size}"
            )
            continue

        mask = np.squeeze(mask)

        crop_region = make_crop_region_v2(
            w, h, box, crop_context, min_factor=min_factor, round_to=round_to
        )

        cx1, cy1, cx2, cy2 = crop_region
        cropped_mask = mask[cy1:cy2, cx1:cx2].copy()

        if bbox_fill:
            cropped_mask[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = 1.0

        seg_item = SEG(
            cropped_image=None,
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
                        "tooltip": "Expand/shrink masks by N pixels when mask_expansion_mode is pixels",
                    },
                ),
                "mask_expansion_mode": (
                    ["pixels", "crop_ratio"],
                    {
                        "default": "pixels",
                        "tooltip": "Use fixed pixel expansion or crop-ratio expansion",
                    },
                ),
                "mask_expansion_ratio": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.001,
                        "tooltip": "Expand/shrink masks by crop ratio when mask_expansion_mode is crop_ratio. 0.05 means 5% of the crop's shorter edge.",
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
        mask_expansion_mode: str = "pixels",
        mask_expansion_ratio: float = 0.0,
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
            mask_expansion_mode: Select fixed pixels or crop-ratio expansion
            mask_expansion_ratio: Expand/shrink masks by crop ratio
            dedup_threshold: IoU threshold for deduplication (0.0 = no dedup)
            bbox_fill: Whether to fill bbox in mask
            round_to: Round crop dimensions to multiple of this value
            offload_model: Whether to offload model to CPU after

        Returns:
            Tuple of (SEGS,)
        """
        # Parse concepts
        concepts_list = parse_concepts(concepts)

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
        if mask_expansion_mode == "crop_ratio":
            if mask_expansion_ratio != 0:
                crop_regions = [
                    make_crop_region(
                        img_w,
                        img_h,
                        box.cpu().numpy(),
                        crop_factor,
                        None,
                        round_to,
                    )
                    for box in combined_boxes
                ]
                combined_masks = dilate_masks_by_crop_ratio(
                    combined_masks, mask_expansion_ratio, crop_regions
                )
        elif mask_expansion != 0:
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


class SAM3MultiConceptGroundingSEGSV2:
    """
    Multi-concept text-based segmentation node that outputs SEGS.

    V2 keeps the same detection and SEGS output behavior as the original node,
    but replaces crop_factor with adaptive crop_context plus an optional minimum
    crop floor.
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
                "crop_context": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Adaptive crop blend from bbox to image context (0.0 = bbox only, 1.0 = max context)",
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
                "min_factor": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.1,
                        "tooltip": "Minimum crop size as a bbox multiplier per axis (0.0 disables the floor)",
                    },
                ),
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
        confidence_threshold: float = 0.3,
        crop_context: float = 0.5,
        drop_size: int = 10,
        min_factor: float = 0.0,
        max_detections_per_concept: int = -1,
        mask_expansion: int = 0,
        dedup_threshold: float = 0.0,
        bbox_fill: bool = False,
        round_to: int = 0,
        offload_model: bool = True,
    ):
        """
        Perform multi-concept text-based segmentation.

        Args:
            sam3_model: SAM3ModelPatcher from LoadSAM3Model node
            image: ComfyUI image tensor [B, H, W, C]
            concepts: Comma-separated text concepts
            confidence_threshold: Minimum confidence for detections
            crop_context: Adaptive context blend in the range [0.0, 1.0]
            drop_size: Minimum size to keep detections
            min_factor: Minimum crop multiplier per axis (0.0 disables the floor)
            max_detections_per_concept: Max detections per concept (-1 for all)
            mask_expansion: Expand/shrink masks by N pixels (positive=expand)
            dedup_threshold: IoU threshold for deduplication (0.0 = no dedup)
            bbox_fill: Whether to fill bbox in mask
            round_to: Round crop dimensions to multiple of this value
            offload_model: Whether to offload model to CPU after

        Returns:
            Tuple of (SEGS,)
        """
        concepts_list = parse_concepts(concepts)

        log.info(
            f"[SAM3 MultiConcept V2] Processing concepts: {concepts_list} "
            f"(crop_context={crop_context:.2f}, min_factor={min_factor:.2f})"
        )

        if not concepts_list:
            pil_image = comfy_image_to_pil(image)
            img_h, img_w = pil_image.size[1], pil_image.size[0]
            return (((img_h, img_w), []),)

        comfy.model_management.load_models_gpu([sam3_model])

        processor = sam3_model.processor
        device = sam3_model.sam3_wrapper.device

        if hasattr(processor, "sync_device_with_model"):
            processor.sync_device_with_model()
        elif hasattr(processor, "device") and str(processor.device) != str(device):
            processor.device = str(device)

        pil_image = comfy_image_to_pil(image)
        img_w, img_h = pil_image.size

        processor.set_confidence_threshold(confidence_threshold)
        base_state = processor.set_image(pil_image)

        all_masks = []
        all_boxes = []
        all_scores = []
        all_labels = []

        for concept in concepts_list:
            state = dict(base_state) if isinstance(base_state, dict) else base_state
            state = processor.set_text_prompt(concept, state)

            masks = state.get("masks", None)
            boxes = state.get("boxes", None)
            scores = state.get("scores", None)

            del state
            gc.collect()

            if masks is None or len(masks) == 0:
                log.info(
                    f"[SAM3 MultiConcept V2] '{concept}': no detections (threshold: {confidence_threshold})"
                )
                continue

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

            all_masks.append(masks)
            if boxes is not None:
                all_boxes.append(boxes)
            if scores is not None:
                all_scores.append(scores)
            all_labels.extend([concept] * len(masks))

            log.info(f"[SAM3 MultiConcept V2] '{concept}': {len(masks)} detections")

        del base_state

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

        if mask_expansion != 0:
            combined_masks = dilate_masks(combined_masks, mask_expansion)

        if dedup_threshold > 0.0:
            before_count = len(combined_masks)
            (combined_masks, combined_boxes, combined_scores, all_labels) = (
                deduplicate_masks_by_iou(
                    combined_masks,
                    combined_boxes,
                    combined_scores,
                    all_labels,
                    dedup_threshold,
                )
            )
            after_count = len(combined_masks)
            log.info(
                f"[SAM3 MultiConcept V2] Merge: {before_count} -> {after_count} masks (IoU threshold: {dedup_threshold})"
            )

        segs = masks_and_boxes_to_segs_v2(
            combined_masks,
            combined_boxes,
            combined_scores,
            all_labels,
            (img_h, img_w),
            crop_context,
            min_factor,
            drop_size,
            bbox_fill,
            round_to,
        )

        log.info(f"[SAM3 MultiConcept V2] Final: {len(segs[1])} SEGS")

        if offload_model:
            sam3_model.unpatch_model()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return (segs,)


class SAM3StagedDetectSEGS:
    """
    Two-stage detection for tiny targets using scope-then-target approach.

    First detects a broad scope (e.g., "hand"), then detects refined targets
    (e.g., "finger nails") within each scope region. This improves accuracy
    for small objects by providing focused context.

    Only outputs the target detections (scope is just for search area).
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
                "scope": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Broad areas to search within, comma-separated (e.g., 'hand,foot')",
                    },
                ),
                "target": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Refined detection targets, comma-separated (e.g., 'fingernail,ring')",
                    },
                ),
                "scope_threshold": (
                    "FLOAT",
                    {
                        "default": 0.3,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Minimum confidence for scope detection",
                    },
                ),
                "target_threshold": (
                    "FLOAT",
                    {
                        "default": 0.3,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Minimum confidence for target detection",
                    },
                ),
                "crop_factor": (
                    "FLOAT",
                    {
                        "default": 1.5,
                        "min": 1.0,
                        "max": 4096.0,
                        "step": 0.1,
                        "tooltip": "Expand scope bbox to create search area (becomes final SEGS crop): <20.0 = factor mode (multiply bbox), >=20.0 = pixel mode (longer edge size)",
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
                "max_scope_detections": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 100,
                        "step": 1,
                        "tooltip": "Maximum scope detections (-1 for all)",
                    },
                ),
                "max_targets_per_scope": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 100,
                        "step": 1,
                        "tooltip": "Maximum targets per scope region (-1 for all)",
                    },
                ),
                "mask_expansion": (
                    "INT",
                    {
                        "default": 0,
                        "min": -100,
                        "max": 100,
                        "step": 1,
                        "tooltip": "Expand/shrink target masks by N pixels when mask_expansion_mode is pixels",
                    },
                ),
                "mask_expansion_mode": (
                    ["pixels", "crop_ratio"],
                    {
                        "default": "pixels",
                        "tooltip": "Use fixed pixel expansion or crop-ratio expansion",
                    },
                ),
                "mask_expansion_ratio": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.001,
                        "tooltip": "Expand/shrink target masks by crop ratio when mask_expansion_mode is crop_ratio. 0.05 means 5% of the crop's shorter edge.",
                    },
                ),
                "scope_dedup_threshold": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "IoU threshold for merging overlapping scope detections (0.0 = no deduplication)",
                    },
                ),
                "group_by_scope": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Group targets by scope: output one SEGS per scope with combined target masks",
                    },
                ),
                "bbox_fill": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Fill bounding box area in mask",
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

    RETURN_TYPES = ("SEGS", "SEGS", "SEGS", "SEGS", "SEGS")
    RETURN_NAMES = (
        "segs",
        "scope_segs",
        "search_segs",
        "raw_target_segs",
        "trimmed_target_segs",
    )
    FUNCTION = "segment"
    CATEGORY = "SAM3/SEGS"

    def segment(
        self,
        sam3_model,
        image,
        scope: str,
        target: str,
        scope_threshold: float = 0.3,
        target_threshold: float = 0.3,
        crop_factor: float = 1.5,
        drop_size: int = 10,
        max_scope_detections: int = -1,
        max_targets_per_scope: int = -1,
        mask_expansion: int = 0,
        scope_dedup_threshold: float = 0.0,
        group_by_scope: bool = False,
        bbox_fill: bool = False,
        round_to: int = 0,
        offload_model: bool = True,
        mask_expansion_mode: str = "pixels",
        mask_expansion_ratio: float = 0.0,
    ):
        """
        Perform two-stage scope-then-target detection.

        Args:
            sam3_model: SAM3ModelPatcher from LoadSAM3Model node
            image: ComfyUI image tensor [B, H, W, C]
            scope: Comma-separated text concepts for broad search areas
            target: Comma-separated text concepts for refined detection
            scope_threshold: Minimum confidence for scope detection
            target_threshold: Minimum confidence for target detection
            crop_factor: Expand scope bbox for search area and final SEGS crops
            drop_size: Minimum size to keep detections
            max_scope_detections: Max scope detections (-1 for all)
            max_targets_per_scope: Max targets per scope region (-1 for all)
            mask_expansion: Expand/shrink target masks by N pixels
            mask_expansion_mode: Select fixed pixels or crop-ratio expansion
            mask_expansion_ratio: Expand/shrink target masks by crop ratio
            scope_dedup_threshold: IoU threshold for merging overlapping scopes
            group_by_scope: If True, output one SEGS per scope with combined targets
            bbox_fill: Whether to fill bbox in mask
            round_to: Round crop dimensions to multiple of this value
            offload_model: Whether to offload model to CPU after

        Returns:
            Tuple containing final target SEGS and staged debug SEGS
        """
        # Validate inputs
        scope_list = parse_concepts(scope)
        target_list = parse_concepts(target)
        grouped_target_label = ", ".join(target_list)

        log.info(f"[SAM3 Staged] Scopes: {scope_list}, Targets: {target_list}")

        if not scope_list or not target_list:
            pil_image = comfy_image_to_pil(image)
            img_h, img_w = pil_image.size[1], pil_image.size[0]
            empty = empty_segs((img_h, img_w))
            return (empty, empty, empty, empty, empty)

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

        # Stage 1: Detect scope regions
        processor.set_confidence_threshold(scope_threshold)
        base_scope_state = processor.set_image(pil_image)

        all_scope_masks = []
        all_scope_boxes = []
        all_scope_scores = []
        all_scope_labels = []

        for scope in scope_list:
            scope_state = (
                dict(base_scope_state)
                if isinstance(base_scope_state, dict)
                else base_scope_state
            )
            scope_state = processor.set_text_prompt(scope, scope_state)

            masks = scope_state.get("masks", None)
            boxes = scope_state.get("boxes", None)
            scores = scope_state.get("scores", None)

            del scope_state
            gc.collect()

            if masks is None or len(masks) == 0 or boxes is None:
                log.info(
                    f"[SAM3 Staged] '{scope}': no scope detections (threshold: {scope_threshold})"
                )
                continue

            all_scope_masks.append(masks)
            all_scope_boxes.append(boxes)
            if scores is not None:
                all_scope_scores.append(scores)
            all_scope_labels.extend([scope] * len(masks))

            log.info(f"[SAM3 Staged] '{scope}': {len(masks)} scope detections")

        del base_scope_state

        if not all_scope_masks:
            log.info(f"[SAM3 Staged] No scope detections found for {scope_list}")
            if offload_model:
                sam3_model.unpatch_model()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            empty = empty_segs((img_h, img_w))
            return (empty, empty, empty, empty, empty)

        scope_masks = torch.cat(all_scope_masks, dim=0)
        scope_boxes = torch.cat(all_scope_boxes, dim=0)
        scope_scores = (
            torch.cat(all_scope_scores, dim=0)
            if len(all_scope_scores) == len(all_scope_masks)
            else torch.ones(len(scope_masks), device=scope_masks.device)
        )

        # Sort by score and limit scope detections
        if scope_scores is not None and len(scope_scores) > 0:
            sorted_indices = torch.argsort(scope_scores, descending=True)
            scope_masks = scope_masks[sorted_indices]
            scope_boxes = scope_boxes[sorted_indices] if scope_boxes is not None else None
            scope_scores = scope_scores[sorted_indices]
            all_scope_labels = [all_scope_labels[i] for i in sorted_indices.tolist()]

            if max_scope_detections > 0 and len(scope_masks) > max_scope_detections:
                scope_masks = scope_masks[:max_scope_detections]
                scope_boxes = scope_boxes[:max_scope_detections] if scope_boxes is not None else None
                scope_scores = scope_scores[:max_scope_detections]
                all_scope_labels = all_scope_labels[:max_scope_detections]

        # Apply deduplication to scope detections
        if scope_dedup_threshold > 0.0:
            before_count = len(scope_masks)
            scope_masks, scope_boxes, scope_scores, all_scope_labels = deduplicate_masks_by_iou(
                scope_masks,
                scope_boxes,
                scope_scores,
                all_scope_labels,
                scope_dedup_threshold,
            )
            after_count = len(scope_masks)
            log.info(f"[SAM3 Staged] Scope dedup: {before_count} -> {after_count} regions (IoU threshold: {scope_dedup_threshold})")

        log.info(f"[SAM3 Staged] Found {len(scope_masks)} scope regions")

        scope_seg_items = []
        scope_masks_np = scope_masks.cpu().numpy()
        scope_boxes_np = scope_boxes.cpu().numpy()
        scope_scores_np = scope_scores.cpu().numpy()
        for mask, box, score, label in zip(
            scope_masks_np, scope_boxes_np, scope_scores_np, all_scope_labels
        ):
            crop_region = make_crop_region(
                img_w, img_h, box, 1.0, None, round_to
            )
            scope_seg_items.append(
                SEG(
                    cropped_image=None,
                    cropped_mask=np.squeeze(mask)[crop_region[1] : crop_region[3], crop_region[0] : crop_region[2]].copy().astype(np.float32),
                    confidence=float(score),
                    crop_region=tuple(map(int, crop_region)),
                    bbox=tuple(map(int, box)),
                    label=label,
                    control_net_wrapper=None,
                )
            )
        scope_segs = ((img_h, img_w), scope_seg_items)

        # Stage 2: Detect targets within each scope region
        all_target_masks = []
        all_target_boxes = []
        all_target_scores = []
        all_target_labels = []
        all_search_regions = []  # Track search region for each target
        search_seg_items = []
        raw_target_seg_items = []
        trimmed_target_seg_items = []

        processor.set_confidence_threshold(target_threshold)

        for scope_idx, scope_box in enumerate(scope_boxes):
            scope_label = all_scope_labels[scope_idx]
            # Get scope mask for validation
            scope_mask = scope_masks[scope_idx].squeeze()  # [H, W]

            # Create search area by expanding scope bbox (this becomes the final SEGS crop)
            x1, y1, x2, y2 = scope_box.cpu().numpy()
            search_region = make_crop_region(
                img_w, img_h, [x1, y1, x2, y2], crop_factor, None, round_to
            )
            sx1, sy1, sx2, sy2 = search_region

            search_mask = torch.zeros(
                (img_h, img_w), dtype=scope_mask.dtype, device=scope_mask.device
            )
            search_mask[sy1:sy2, sx1:sx2] = 1.0
            search_seg_items.append(
                make_debug_seg(
                    search_mask,
                    search_region,
                    scope_scores[scope_idx],
                    f"{scope_label}:search",
                    search_region,
                )
            )

            # Crop image to search area
            cropped_pil = pil_image.crop((sx1, sy1, sx2, sy2))

            # Detect targets in cropped region
            base_target_state = processor.set_image(cropped_pil)

            target_masks = []
            target_boxes = []
            target_scores = []
            target_labels = []

            for target in target_list:
                target_state = (
                    dict(base_target_state)
                    if isinstance(base_target_state, dict)
                    else base_target_state
                )
                target_state = processor.set_text_prompt(target, target_state)

                masks = target_state.get("masks", None)
                boxes = target_state.get("boxes", None)
                scores = target_state.get("scores", None)

                del target_state
                gc.collect()

                if masks is None or len(masks) == 0:
                    log.info(
                        f"[SAM3 Staged] Scope {scope_idx} '{scope_label}', target '{target}': no targets found"
                    )
                    continue

                target_masks.append(masks)
                if boxes is not None:
                    target_boxes.append(boxes)
                if scores is not None:
                    target_scores.append(scores)
                target_labels.extend([target] * len(masks))

                log.info(
                    f"[SAM3 Staged] Scope {scope_idx} '{scope_label}', target '{target}': {len(masks)} raw targets"
                )

            del base_target_state

            if not target_masks:
                log.info(
                    f"[SAM3 Staged] Scope {scope_idx} '{scope_label}': no targets found"
                )
                continue

            target_masks_crop = torch.cat(target_masks, dim=0)
            target_boxes_crop = torch.cat(target_boxes, dim=0) if target_boxes else None
            target_scores_crop = (
                torch.cat(target_scores, dim=0)
                if len(target_scores) == len(target_masks)
                else torch.ones(len(target_masks_crop), device=target_masks_crop.device)
            )

            # Sort and limit targets per scope
            if target_scores_crop is not None and len(target_scores_crop) > 0:
                sorted_indices = torch.argsort(target_scores_crop, descending=True)
                target_masks_crop = target_masks_crop[sorted_indices]
                target_boxes_crop = target_boxes_crop[sorted_indices] if target_boxes_crop is not None else None
                target_scores_crop = target_scores_crop[sorted_indices]
                target_labels = [target_labels[i] for i in sorted_indices.tolist()]

                if max_targets_per_scope > 0 and len(target_masks_crop) > max_targets_per_scope:
                    target_masks_crop = target_masks_crop[:max_targets_per_scope]
                    target_boxes_crop = target_boxes_crop[:max_targets_per_scope] if target_boxes_crop is not None else None
                    target_scores_crop = target_scores_crop[:max_targets_per_scope]
                    target_labels = target_labels[:max_targets_per_scope]

            log.info(
                f"[SAM3 Staged] Scope {scope_idx} '{scope_label}': found {len(target_masks_crop)} raw targets"
            )

            # Validate and trim targets by scope mask
            valid_count = 0

            if group_by_scope:
                # Group mode: combine all targets within this scope into one mask
                # Union all target masks
                combined_mask_crop = torch.any(target_masks_crop > 0.5, dim=0).float()

                # Transform to full image
                target_mask_full = torch.zeros((img_h, img_w), dtype=combined_mask_crop.dtype, device=combined_mask_crop.device)
                target_mask_full[sy1:sy2, sx1:sx2] = combined_mask_crop
                raw_box_full = bbox_from_mask(target_mask_full)
                if raw_box_full is not None:
                    raw_score = (
                        target_scores_crop.max()
                        if target_scores_crop is not None and len(target_scores_crop) > 0
                        else torch.tensor(1.0)
                    )
                    raw_target_seg_items.append(
                        make_debug_seg(
                            target_mask_full,
                            raw_box_full,
                            raw_score,
                            grouped_target_label,
                            search_region,
                        )
                    )

                # Trim by scope mask (intersection)
                target_mask_trimmed = target_mask_full * scope_mask

                # Check if trimmed mask has sufficient content
                if target_mask_trimmed.sum() > 0:
                    # Recalculate bbox from trimmed mask
                    mask_np = target_mask_trimmed.cpu().numpy()
                    rows = np.any(mask_np > 0.5, axis=1)
                    cols = np.any(mask_np > 0.5, axis=0)
                    if np.any(rows) and np.any(cols):
                        y_indices = np.where(rows)[0]
                        x_indices = np.where(cols)[0]
                        min_y, max_y = y_indices[0], y_indices[-1] + 1
                        min_x, max_x = x_indices[0], x_indices[-1] + 1
                        target_box_full = torch.tensor([min_x, min_y, max_x, max_y])

                        # Use max score from targets
                        if target_scores_crop is not None and len(target_scores_crop) > 0:
                            target_score = target_scores_crop.max()
                        else:
                            target_score = torch.tensor(1.0)

                        all_target_masks.append(target_mask_trimmed)
                        all_target_boxes.append(target_box_full)
                        all_target_scores.append(target_score)
                        all_target_labels.append(grouped_target_label)
                        all_search_regions.append(search_region)  # Store search region
                        trimmed_target_seg_items.append(
                            make_debug_seg(
                                target_mask_trimmed,
                                target_box_full,
                                target_score,
                                grouped_target_label,
                                search_region,
                            )
                        )
                        valid_count += 1

            else:
                # Individual mode: output each target separately
                for t_idx in range(len(target_masks_crop)):
                    # Transform mask to full image
                    target_mask_full = torch.zeros((img_h, img_w), dtype=target_masks_crop.dtype, device=target_masks_crop.device)
                    target_mask_crop = target_masks_crop[t_idx].squeeze()
                    target_mask_full[sy1:sy2, sx1:sx2] = target_mask_crop
                    if target_boxes_crop is not None:
                        tx1, ty1, tx2, ty2 = target_boxes_crop[t_idx].detach().cpu().numpy()
                        raw_box_full = torch.tensor(
                            [tx1 + sx1, ty1 + sy1, tx2 + sx1, ty2 + sy1],
                            dtype=torch.float32,
                        )
                    else:
                        raw_box_full = bbox_from_mask(target_mask_full)

                    if raw_box_full is not None:
                        raw_target_seg_items.append(
                            make_debug_seg(
                                target_mask_full,
                                raw_box_full,
                                target_scores_crop[t_idx],
                                target_labels[t_idx],
                                search_region,
                            )
                        )

                    # Trim by scope mask (intersection)
                    target_mask_trimmed = target_mask_full * scope_mask

                    # Check if trimmed mask has sufficient content
                    if target_mask_trimmed.sum() > 0:
                        # Recalculate bbox from trimmed mask
                        mask_np = target_mask_trimmed.cpu().numpy()
                        rows = np.any(mask_np > 0.5, axis=1)
                        cols = np.any(mask_np > 0.5, axis=0)
                        if np.any(rows) and np.any(cols):
                            y_indices = np.where(rows)[0]
                            x_indices = np.where(cols)[0]
                            min_y, max_y = y_indices[0], y_indices[-1] + 1
                            min_x, max_x = x_indices[0], x_indices[-1] + 1
                            target_box_full = torch.tensor([min_x, min_y, max_x, max_y])

                            all_target_masks.append(target_mask_trimmed)
                            all_target_boxes.append(target_box_full)
                            if target_scores_crop is not None:
                                all_target_scores.append(target_scores_crop[t_idx])
                            else:
                                all_target_scores.append(torch.tensor(1.0))
                            all_target_labels.append(target_labels[t_idx])
                            all_search_regions.append(search_region)  # Store search region
                            trimmed_target_seg_items.append(
                                make_debug_seg(
                                    target_mask_trimmed,
                                    target_box_full,
                                    all_target_scores[-1],
                                    target_labels[t_idx],
                                    search_region,
                                )
                            )
                            valid_count += 1

            log.info(
                f"[SAM3 Staged] Scope {scope_idx} '{scope_label}': {valid_count} targets after scope validation"
            )

        # Check if we found any targets
        if not all_target_masks:
            log.info("[SAM3 Staged] No targets found across all scope regions")
            if offload_model:
                sam3_model.unpatch_model()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            empty = empty_segs((img_h, img_w))
            return (
                empty,
                scope_segs,
                ((img_h, img_w), search_seg_items),
                ((img_h, img_w), raw_target_seg_items),
                ((img_h, img_w), trimmed_target_seg_items),
            )

        # Combine all target detections
        combined_masks = torch.stack(all_target_masks, dim=0)
        combined_boxes = torch.stack(all_target_boxes, dim=0)
        combined_scores = torch.stack(all_target_scores, dim=0) if all_target_scores else torch.ones(len(all_target_masks))

        # Apply mask expansion/erosion
        if mask_expansion_mode == "crop_ratio":
            if mask_expansion_ratio != 0:
                combined_masks = dilate_masks_by_crop_ratio(
                    combined_masks, mask_expansion_ratio, all_search_regions
                )
        elif mask_expansion != 0:
            combined_masks = dilate_masks(combined_masks, mask_expansion)

        labels = all_target_labels

        # Convert to SEGS using search regions as crop regions (no double expansion)
        seg_items = []
        masks_np = combined_masks.cpu().numpy()
        boxes_np = combined_boxes.cpu().numpy()
        scores_np = combined_scores.cpu().numpy()

        for i, (mask, box, score, label, crop_region) in enumerate(
            zip(masks_np, boxes_np, scores_np, labels, all_search_regions)
        ):
            # Get bbox coordinates
            x1, y1, x2, y2 = box

            # Skip if too small
            if (x2 - x1) < drop_size or (y2 - y1) < drop_size:
                log.info(f"[SAM3 Staged] Filtered '{label}': bbox size {int(x2-x1)}x{int(y2-y1)} < drop_size {drop_size}")
                continue

            # Ensure mask is 2D (H, W)
            mask = np.squeeze(mask)

            # Use the search region as crop region (already expanded by crop_factor)
            cx1, cy1, cx2, cy2 = crop_region

            # Extract cropped mask
            cropped_mask = mask[cy1:cy2, cx1:cx2].copy()

            # Apply bbox fill if requested
            if bbox_fill:
                cropped_mask[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = 1.0

            # Create SEG item
            seg_item = SEG(
                cropped_image=None,
                cropped_mask=cropped_mask.astype(np.float32),
                confidence=float(score),
                crop_region=tuple(crop_region),
                bbox=tuple(map(int, box)),
                label=label,
                control_net_wrapper=None,
            )
            seg_items.append(seg_item)

        segs = ((img_h, img_w), seg_items)

        if group_by_scope:
            log.info(f"[SAM3 Staged] Final: {len(segs[1])} scope SEGS (grouped targets)")
        else:
            log.info(f"[SAM3 Staged] Final: {len(segs[1])} target SEGS")

        # Offload model if requested
        if offload_model:
            sam3_model.unpatch_model()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return (
            segs,
            scope_segs,
            ((img_h, img_w), search_seg_items),
            ((img_h, img_w), raw_target_seg_items),
            ((img_h, img_w), trimmed_target_seg_items),
        )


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
    "SAM3MultiConceptGroundingSEGSV2": SAM3MultiConceptGroundingSEGSV2,
    "SAM3StagedDetectSEGS": SAM3StagedDetectSEGS,
    "SAM3GroundingToSEGS": SAM3GroundingToSEGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SAM3MultiConceptGroundingSEGS": "SAM3 Multi-Concept to SEGS",
    "SAM3MultiConceptGroundingSEGSV2": "SAM3 Multi-Concept to SEGS V2",
    "SAM3StagedDetectSEGS": "SAM3 Staged Detect SEGS",
    "SAM3GroundingToSEGS": "SAM3 Grounding to SEGS",
}
