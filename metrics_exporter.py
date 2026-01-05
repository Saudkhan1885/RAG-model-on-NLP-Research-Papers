from prometheus_client import start_http_server, Gauge
import pandas as pd
import time
import os

# Gauges for metrics
ar_gauge = Gauge('avg_ar', 'Average Answer Relevance')
hr_gauge = Gauge('avg_hr', 'Average Hallucination Rate')
cp_gauge = Gauge('avg_cp', 'Average Context Precision')
latency_gauge = Gauge('avg_latency_ms', 'Average Latency')

start_http_server(8000)  # Port Prometheus scrapes

print("Exporter running on :8000—Prometheus scrapes every 15s.")

while True:
    try:
        csv_path = os.path.join(os.path.dirname(__file__), 'experiment_results.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            if not df.empty:
                ar_gauge.set(df['ar'].mean() if 'ar' in df.columns else 0)
                hr_gauge.set(df['hr'].mean() if 'hr' in df.columns else 0)
                cp_gauge.set(df['cp'].mean() if 'cp' in df.columns else 0)
                latency_gauge.set(df['latency_ms'].mean() if 'latency_ms' in df.columns else 0)
        else:
            # Set default values if file doesn't exist
            ar_gauge.set(0)
            hr_gauge.set(0)
            cp_gauge.set(0)
            latency_gauge.set(0)
    except Exception as e:
        print(f"Error reading metrics: {e}")
    
    time.sleep(15)  # Match scrape_interval