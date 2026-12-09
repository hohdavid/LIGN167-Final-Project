# Raw human ratings

Put one file per rater here:

- the text block they pasted to you, saved as `<firstname_lastname>.txt` (the file may contain chat text around the block, or several blocks); and/or
- the CSV they downloaded from `rate.html`.

Then run `python scripts/merge_ratings.py`. It verifies checksums, flags incomplete or duplicate submissions, and writes `../item_means.csv`, `../ratings_long.csv` and `../reliability.json`.

Never put synthetic files here: the merge refuses them.
