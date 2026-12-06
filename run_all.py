"""Run the complete workflow in order (SHAP is optional and can take time)."""
import subprocess
import sys

SCRIPTS = [
    "create_dataset.py",
    "analyze_and_visualize.py",
    "train_and_save.py",
]

def run(script):
    print(f"\n{'=' * 12} Running {script} {'=' * 12}", flush=True)
    subprocess.run([sys.executable, script], check=True)

if __name__ == "__main__":
    for item in SCRIPTS:
        run(item)
    print("\nCore project completed.")
    print("Optional: run `python explain_shap.py` to create SHAP plots.")
    print("Then run `python 'app (1).py'` to start the Flask API.")
