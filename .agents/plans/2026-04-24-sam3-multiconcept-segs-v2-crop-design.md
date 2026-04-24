# SAM3 Multi-Concept to SEGS V2 Crop Design

## Goal

Fix the current `crop_factor` behavior in `SAM3 Multi-Concept to SEGS`, where large bounding boxes can produce excessively large crops and too much downstream context.

The V2 node should keep the crop control easy to reason about while adapting automatically to large bounding boxes.

## Approved User-Facing API

- Create a V2 node for `SAM3 Multi-Concept to SEGS`
- Replace `crop_factor` with `crop_context`
- `crop_context` range: `0.0..1.0`
- Optional `min_factor`
- `min_factor = 0.0` disables the floor

## User Mental Model

- `crop_context = 0.0` means crop only the bbox
- Larger `crop_context` always means a larger crop
- Large bboxes should receive less extra context automatically
- Small bboxes should still receive meaningful surrounding context

This keeps the control monotonic and predictable, unlike the current bbox multiplier model.

## Crop Formula

Per detection:

```text
occupancy = max(bbox_w / image_w, bbox_h / image_h)
adaptive = 1.0 - occupancy

crop_w = bbox_w + (image_w - bbox_w) * crop_context * adaptive
crop_h = bbox_h + (image_h - bbox_h) * crop_context * adaptive
```

Then:

- center the crop around the bbox center
- normalize to image bounds using the existing region logic
- apply `round_to` if requested

## Optional Minimum Floor

If `min_factor > 0.0`:

```text
min_crop_w = bbox_w * min_factor
min_crop_h = bbox_h * min_factor
crop_w = max(crop_w, min_crop_w)
crop_h = max(crop_h, min_crop_h)
```

This floor is a safety override for tiny boxes and should not change the main adaptive behavior when disabled.

## Non-Goals

- Do not keep the old dual-purpose `<20 factor / >=20 pixel-guided` API in V2
- Do not expose extra shaping parameters unless implementation proves the baseline formula is insufficient

## Rationale

- The current multiplier-based design scales context directly with bbox size, which over-expands already-large detections.
- The approved formula keeps the user control monotonic.
- The adaptive term reduces added context as bbox occupancy approaches the image size.
- The control is easier to explain as "context amount" than as a bbox multiplier.

## Confidence

- Design direction: high
- Baseline formula suitability: high
- Need for additional exposed tuning: low
