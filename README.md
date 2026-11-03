# CROP-DISEASE-ANALISER-AND-RECOMMENDER
To develop an system using python to detect crop diseases from leaf images and recommend suitable fertilizers for improved yield and sustainability.
=======================================================
  CROP DISEASE ANALYSER — COMPLETE SETUP GUIDE
=======================================================

YOUR FOLDER STRUCTURE:
  C:\Python_project\procodenew\
  ├── train\                  <-- from Kaggle download
  │   ├── Apple___Apple_scab\
  │   ├── Apple___Black_rot\
  │   ├── ... (38 folders)
  │   └── Tomato___healthy\
  ├── valid\                  <-- from Kaggle download
  │   └── ... (same 38 folders)
  ├── train_model.py
  ├── validate_model.py
  ├── predict.py
  ├── app.py
  └── requirements.txt


=======================================================
  STEP 1 — INSTALL PACKAGES
=======================================================
Open Command Prompt and run:

  python -m pip install torch torchvision numpy matplotlib seaborn scikit-learn pillow streamlit


=======================================================
  STEP 2 — TRAIN THE MODEL
=======================================================
  cd C:\Python_project\procodenew
  python train_model.py

  Time: ~45 min (GPU) or ~3-4 hours (CPU)
  Output: model_output\ folder with best_model.pth


=======================================================
  STEP 3 — VALIDATE (OPTIONAL)
=======================================================
  python validate_model.py

  Output: confusion matrix, classification report


=======================================================
  STEP 4 — LAUNCH WEB APP
=======================================================
  streamlit run app.py

  Open browser at: http://localhost:8501
  Upload a leaf image and click Analyse!


=======================================================
  STEP 5 — OR USE COMMAND LINE (OPTIONAL)
=======================================================
  python predict.py --image "C:\path\to\leaf.jpg"


=======================================================
  COMMON ERRORS & FIXES
=======================================================

ERROR: FileNotFoundError: procodenew/train
FIX:   Open train_model.py and check BASE_DIR is:
       BASE_DIR = r"C:\Python_project\procodenew"
       Make sure train\ and valid\ are inside that folder.

ERROR: pip is not recognized
FIX:   Use: python -m pip install ...

ERROR: No module named 'torch'
FIX:   Run: python -m pip install torch torchvision

ERROR: Model not found
FIX:   Run train_model.py FIRST before app.py

ERROR: Multiprocessing / BrokenPipeError on Windows
FIX:   num_workers is already set to 0 in the code.
       This is the correct setting for Windows.


=======================================================
  EXPECTED RESULTS
=======================================================
  Top-1 Accuracy : 96 - 98%
  Top-5 Accuracy : 99%+
  Classes        : 38 (PlantVillage dataset)
