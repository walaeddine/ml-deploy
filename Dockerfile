# Use official lightweight Python image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Copy requirements first to leverage Docker cache
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY config/ config/
COPY py_fuel/ py_fuel/
COPY app.py .
COPY schemas.py .

# Copy trained model
# Using output/ directory
COPY output/isolation_forest.joblib output/

# Expose port (FastAPI default)
EXPOSE 8000

# Run the application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
