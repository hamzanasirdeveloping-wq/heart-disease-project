FRONTEND INSTALLATION

1. Extract this ZIP.
2. Copy the `templates` folder into your existing Heart_Disease_Project folder.
3. Copy the `static` folder into your existing Heart_Disease_Project folder.
4. Copy this package's `app.py` into the project root.
5. Keep models/heart_disease_pipeline.pkl from your trained project.

If you already have `app (1).py`, keep it as a backup. Run the new app.py:

    python app.py

Open http://127.0.0.1:5000/

The frontend sends all 13 feature fields to Flask's /predict endpoint.
Model probabilities are model outputs, not actual medical risk estimates.
This is an educational project only, not a diagnostic or medical decision tool.
