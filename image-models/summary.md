| Config | Runs | Wall s per image, mean (min-max) | Prompt encode s | Sampling s (s/step) | Decode s | Peak VRAM MiB | Peak GTT MiB | Peak sd-cli RSS MiB | Junction max C |
|---|---|---|---|---|---|---|---|---|---|
| klein4b-bf16-offload-vaetile | 3 | 62.3 (59.5-63.7) | 17.1 | 36.3 (9.08) | 7.7 | 7,502 | 898 | 7,764 | 84 |
| klein4b-bf16-offload | 3 | 85.1 (79.2-93.6) | 19.3 | 38.7 (9.68) | 25.9 | 7,574 | 1,908 | 8,092 | 84 |
| klein4b-bf16-nooffload | 1 | 76.0 (76.0-76.0) | 14.8 | 36.7 (9.18) | 23.5 | 7,502 | 1,908 | 5,113 | 82 |
| zimage | 2 | 550.2 (522.6-577.7) | 20.1 | 503.7 (18.00) | 24.5 | 7,626 | 1,561 | 7,753 | 95 |
| kromoss | 3 | 100.3 (96.4-105.0) | 3.8 | 92.7 (11.58) | 2.3 | 7,637 | 692 | 7,285 | 90 |

Crashed tries (segfaults in the first 30 s, retried; logs kept as *.tryN.fail.log): 9 of 21 tries in the runs above.
