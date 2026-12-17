| Split | Method | n | IoU | Dice | Contour dist. (nm) | Undefined | Mean dose | Time / layout |
|---|---|---|---|---|---|---|---|---|
| Held-out layouts | Uniform | 12 | 0.129 | 0.189 | 2.45 | 6/12 | 0.292 | 0.01 ms |
| Held-out layouts | Physics 35 | 12 | 0.320 | 0.416 | 0.79 | 4/12 | 0.331 | 49.52 ms |
| Held-out layouts | ML | 12 | 0.207 | 0.252 | 0.90 | 8/12 | 0.311 | 0.87 ms |
| Held-out layouts | ML + refine 5 | 12 | 0.240 | 0.329 | 1.15 | 4/12 | 0.320 | 7.46 ms |
| Held-out layouts | U-Net BO | 12 | 0.492 | 0.624 | 0.68 | 1/12 | 0.507 | 335 s (335 s w/o twin queries) |
| Unseen bowties | Uniform | 8 | 0.652 | 0.789 | 0.97 | 0/8 | 0.219 | 0.00 ms |
| Unseen bowties | Physics 35 | 8 | 0.795 | 0.886 | 0.54 | 0/8 | 0.239 | 50.11 ms |
| Unseen bowties | ML | 8 | 0.794 | 0.885 | 0.57 | 0/8 | 0.296 | 0.96 ms |
| Unseen bowties | ML + refine 5 | 8 | 0.762 | 0.865 | 0.62 | 0/8 | 0.236 | 8.29 ms |
| Unseen bowties | U-Net BO | 8 | 0.902 | 0.949 | 0.26 | 0/8 | 0.381 | 321 s (321 s w/o twin queries) |
| Process shift | Uniform | 12 | 0.003 | 0.005 | 4.67 | 10/12 | 0.292 | 0.00 ms |
| Process shift | Physics 35 | 12 | 0.082 | 0.127 | 1.94 | 6/12 | 0.331 | 48.53 ms |
| Process shift | ML | 12 | 0.097 | 0.148 | 1.49 | 8/12 | 0.311 | 0.85 ms |
| Process shift | ML + refine 5 | 12 | 0.069 | 0.105 | 2.23 | 8/12 | 0.320 | 9.20 ms |
| Process shift | U-Net BO | 12 | 0.213 | 0.315 | 1.16 | 2/12 | 0.507 | 335 s (335 s w/o twin queries) |
