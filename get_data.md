# Getting the data

The data file is not committed (69.4 MB, licence of the dataset owners).

1. Open the UNSW Canberra TON_IoT page: https://research.unsw.edu.au/projects/toniot-datasets
   (dataset DOI 10.21227/fesz-dm97).
2. Download `Train_Test_datasets/Train_Test_Network_dataset/train_test_network.csv`.
3. Save it as `data/train_test_network.csv` in this repository.
4. Check the file:

   | property | expected value |
   |---|---|
   | rows (without header) | 461,043 |
   | columns | 45 |
   | SHA-256 | `4c582e07e55364c96877cd2b9b9ec848d46c9597ca661641c6d7424831e459b7` |
   | MD5 | `e4a795cf884f67f71b28afa98efc4c14` |

   `pytest tests/test_data.py` (check D1) fails if any of these differ.

Note: several repositories describe a 211,043-row file with the same name (50,000 normal
rows). That is a different release; the plan, the three compared papers and this code use
the 461,043-row version (300,000 normal).

## Provenance

The file was downloaded from the official UNSW Canberra TON_IoT repository
(Train_Test_datasets/Train_Test_Network_dataset) on 2026-12-16. Its SHA-256 matches
the value above.