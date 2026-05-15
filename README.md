# inventory_ai

`inventory_ai` is a Streamlit analytics app for inventory and product sales analysis.

## Features
- Sales trend analysis
- Inventory-focused business metrics
- Modular structure for data loading, feature engineering, modeling, and UI

## Project Structure
- `app.py` - Streamlit app entry point
- `business/` - business logic modules
- `data/` - data loading and preprocessing
- `features/` - feature engineering
- `models/` - modeling/evaluation logic
- `ui/` - Streamlit UI components
- `config/` - settings/configuration

## Dataset
Current dataset file:
- `overall_product_sale_with_active.csv`

## Run Locally
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Docker
Build image:
```bash
docker build -t inventory-ai .
```

Run container:
```bash
docker run -p 8501:8501 inventory-ai
```

If you use compose:
```bash
docker compose up --build
```

## Notes
- Keep secrets and local environment files out of git.
- Add a `.env` file only for local development if needed.
