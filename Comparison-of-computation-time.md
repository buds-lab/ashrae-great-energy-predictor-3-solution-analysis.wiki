We compare the execution time of the top-5 winning solutions in the below table:

| Solution | Preprocessing | Feature engineering | Training | Prediction | Ensembling | Total (minutes) |
|----------|--------------:|--------------------:|---------:|-----------:|-----------:|----------------:|
| Rank 1   |             9 |                 128 |     7440 |        708 |         35 |            8320 |
| Rank 2   |            36 |                  24 |     1850 |         94 |          7 |            2011 |
| Rank 3   |           178 |                  12 |      501 |        100 |         14 |             805 |
| Rank 4   |            40 |                   7 |       85 |         46 |          6 |             184 |
| Rank 5   |             3 |                   9 |       13 |         20 |         16 |              61 |

Note that, all solutions were reproduction on AWS EC2 (g4dn.4xlarge) using Deep Learning AMI.