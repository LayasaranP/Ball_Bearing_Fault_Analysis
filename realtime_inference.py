from src.data import load_signal
from src.models import cnn_model
from src.inference.monitor import BearingMonitor

demo_sig   = load_signal("/content/IR111.xlsx")
monitor    = BearingMonitor(cnn_model, threshold=0.7)
predictions = monitor.ingest(demo_sig)

for i, p in enumerate(predictions):
    status = "🚨 FAULT" if p["alert"] else "✓  OK"
    print(f"  Window {i+1}: {status}  |  {p['class_name']} ({p['confidence']*100:.1f}%)  |  {p['probs']}")