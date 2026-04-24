# SAM3 Multi-Concept to SEGS crop factor V2

- [x] Inspect current `SAM3 Multi-Concept to SEGS` crop behavior and surrounding patterns
- [x] Identify why large bbox values create excessive crop context
- [x] Clarify the desired V2 behavior for adaptive crop scaling
- [x] Propose 2-3 design approaches with trade-offs
- [x] Present a recommended V2 design without implementation
- [x] Implement `SAM3 Multi-Concept to SEGS V2` with adaptive crop context
- [x] Verify syntax and representative adaptive crop behavior
- [x] Add a short review section summarizing the design decision

## Review

- Approved design for `SAM3 Multi-Concept to SEGS V2`.
- Replace `crop_factor` with `crop_context` in the range `0.0..1.0`.
- Compute crop size as bbox size plus adaptive context based on remaining image room and bbox occupancy.
- Keep `min_factor` optional, with `0.0` disabling the floor.
- Do not carry over the old mixed factor/pixel-mode behavior into V2.
- Implementation kept the original node unchanged and added a separate V2 node plus isolated helpers.
- Verification passed via `uv run --no-project python -m py_compile nodes/sam3_segs_nodes.py`.
- Representative adaptive behavior check passed using extracted helper execution with `uv run --no-project --with numpy`.
