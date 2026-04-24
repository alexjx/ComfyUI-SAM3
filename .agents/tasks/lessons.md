# Lessons

- For adaptive crop logic, preserve the invariant that the final crop must never be smaller than the bbox, even if upstream detections extend outside image bounds or ratio math goes negative.
