.PHONY: data train test dashboard install

# Install all pinned dependencies
install:
	pip install -r requirements.txt

# Verify raw data exists and show basic stats
data:
	@echo "Checking raw data files..."
	@python -c "from src.data.loader import load_all; r,m,u = load_all('ml-1m'); print(f'Ratings: {len(r):,}  Movies: {len(m):,}  Users: {len(u):,}')"
	@echo "Raw data OK."

# Run the notebook headlessly (requires jupyter)
train:
	jupyter nbconvert --to notebook --execute --inplace notebooks/recommendation_system.ipynb
	@echo "Training pipeline complete."

# Run all unit tests
test:
	pytest tests/ -v --tb=short

# Launch the Streamlit dashboard
dashboard:
	streamlit run dashboard/app.py
