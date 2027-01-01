# Movie Review Sentiment

[![checks](https://github.com/N4D3RI/movie-review-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/N4D3RI/movie-review-sentiment/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-black.svg)](LICENSE)

Finds negative movie reviews. Built to answer one question: how much machinery do you really need?

![Overview](docs/overview.png)

## The answer

Not much. I tested four models on 23,535 reviews they had never seen.

| Model | F1 |
| --- | --- |
| Constant guess | 0.00 |
| **TF-IDF + logistic regression** | **0.88** |
| Same, plus spaCy lemmatizing | 0.88 |
| 500 LightGBM trees | 0.87 |

Lemmatizing added about seven minutes of work and nothing to the score. The boosted trees memorized the training set and came in last of the real models. The simple one ties for first and trains in seconds, so that is the one I would run.

## Where it breaks

I wrote a few reviews of my own to find the edges.

| Review | Chance it is positive |
| --- | --- |
| Worst thing I have seen this year. Save your money. | 0% |
| A masterpiece. Every frame is deliberate. | 78% |
| Not bad. I went in expecting nothing and came out still thinking about it. | 18% |

It misses the last one because it counts words and ignores their order, so "not bad" is just "not" and "bad." That is fine for sending reviews to a moderator. It is not fine for deleting them automatically, and that is where a transformer would be worth paying for.

## Run it

```bash
git clone https://github.com/N4D3RI/movie-review-sentiment.git
cd movie-review-sentiment
pip install -r requirements.txt
python -m spacy download en_core_web_sm

export IMDB_REVIEWS_PATH=/path/to/imdb_reviews.tsv
python train_sentiment_models.py
```

[Full writeup](docs/WRITEUP.md) has the charts, all eight custom reviews and next steps.

**Stack:** scikit-learn, spaCy, NLTK, LightGBM

**Data:** IMDB polarity reviews, 47,331 labeled, not included here. They come from the [Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011). The scripts read a single TSV with review, pos and ds_part columns, saved as data/imdb_reviews.tsv or set with IMDB_REVIEWS_PATH. Code is [MIT](LICENSE).
