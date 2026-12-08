# Dataset provenance
The included `spam.csv` is the exact file supplied by the student in `archive.zip`. Its size and schema match the Kaggle SMS Spam Collection export (https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset); the archive itself has no source metadata, so the group should confirm the download origin. Original corpus: Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84. UCI lists CC BY 4.0; Kaggle's copy lists license as unknown. Do not assume permission to republish the CSV. Keep it in the local project; the public repository should contain the source link and retrieval instructions, not raw messages. The local ZIP contains the student-supplied copy for reproducibility.

## Getting the data after cloning
Download `spam.csv` from the Kaggle link above (or use the copy in the submitted ZIP) and place it in this `data/` folder, then run `python train.py`.
