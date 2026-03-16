# Fake News Classifier

End-to-end pipeline for fake news classification: scrape fact-checking sites to build a labeled dataset, train and compare multiple ML models (TF-IDF baselines → transformer fine-tuning → LLM classifiers), then scrape news outlets and rate their articles for reliability.

## Quick Start

```bash
# Install dependencies
pip install -e ".[dev]"

# 1. Scrape fact-check sites (or load external datasets)
python scripts/01_scrape_factcheck.py --sources snopes politifact --pages 5

# 2. Build dataset (with optional LIAR/ISOT datasets)
python scripts/02_build_dataset.py --liar-path data/raw/liar/train.tsv

# 3. Train models
python scripts/03_train_models.py --skip-transformer --skip-llm  # TF-IDF only (fast)
python scripts/03_train_models.py                                  # All models

# 4. Evaluate and compare
python scripts/04_evaluate.py

# 5. Scrape news articles
python scripts/05_scrape_news.py --outlets reuters bbc foxnews --max-articles 50

# 6. Rate articles and generate reports
python scripts/06_rate_articles.py --model tfidf_logistic_regression
```

## Models

| Model | Type | Training Time | Cost |
|-------|------|---------------|------|
| TF-IDF + Logistic Regression | Baseline | ~seconds | Free |
| TF-IDF + SVM | Baseline | ~seconds | Free |
| TF-IDF + Random Forest | Baseline | ~seconds | Free |
| TF-IDF + XGBoost | Baseline | ~seconds | Free |
| DistilBERT | Transformer | ~minutes (GPU) | Free |
| Claude (few-shot) | LLM API | N/A | ~$0.003/article |

## Data Sources

**Fact-check scrapers**: Snopes, PolitiFact, Full Fact (UK)

**External datasets** (download separately):
- [LIAR dataset](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip) (~12.8K labeled statements)
- [ISOT Fake News Dataset](https://www.uvic.ca/ecs/ece/isot/datasets/fake-news/index.php) (~44K articles)

**Rating scale**: true → mostly_true → mixed → mostly_false → false

## Project Structure

```
src/
├── scrapers/          # Fact-check + news outlet scrapers
├── data/              # Database, normalization, preprocessing, splits
├── models/            # TF-IDF, transformer, LLM, ensemble classifiers
├── evaluation/        # Metrics, model comparison, cost analysis
└── rating/            # Article rating pipeline + reports
scripts/               # Numbered pipeline scripts (01-06)
tests/                 # Test suite
```

## Configuration

Edit `config/settings.yaml` for scraping delays, model hyperparameters, and API keys. Set `ANTHROPIC_API_KEY` environment variable for LLM classification.

## Testing

```bash
pytest tests/ -v
```
