# BigQuery Setup for Site-Watch

## 1. Create Google Cloud Project

1. Go to: https://console.cloud.google.com/
2. Sign in with Google account
3. Click "Select a project" → "New Project"
4. Name it: `site-watch`
5. Click "Create"

## 2. Enable BigQuery API

1. Go to: https://console.cloud.google.com/apis/library/bigquery.googleapis.com
2. Make sure your project is selected
3. Click "Enable"

## 3. Set Up Authentication (gcloud CLI)

```bash
# Install gcloud CLI
brew install google-cloud-sdk

# Login
gcloud auth login
gcloud auth application-default login
gcloud config set project YOUR_PROJECT_ID
```

## 4. Install Python Dependencies

```bash
pip install google-cloud-bigquery pandas pyarrow db-dtypes
```

## 5. Test

```bash
python gdelt_bigquery.py --test
```

## Free Tier

- 1 TB queries/month FREE
- GDELT is public data, no storage costs
