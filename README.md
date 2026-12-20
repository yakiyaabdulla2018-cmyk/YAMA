# DLC Assignment 1: CIC-IDS2017

Run the six executed notebooks in numerical order from the project root. Each notebook contains one assignment task and its visible code outputs. Task 5 evaluates the clean held-out test set; Task 6 is an intentionally leaky diagnostic experiment.

## Dataset and integrity

Extract the eight CSV files from the official `MachineLearningCSV.zip` into `data/`. The raw CSVs and archive must not be uploaded to Moodle or a public repository. On this machine the archive is `C:\Users\blood\Downloads\MachineLearningCSV.zip` and the supplied digest file is `C:\Users\blood\Downloads\MachineLearningCSV.md5`. The archive MD5 was independently computed as **4f83860afbf29cac8163854095bf6cf7** and matches the value in the digest file. Its entry is named `MachineLearningCVE.zip`, so the digest value matches but the filename does not; verify the source of the digest file before presenting it as official evidence. The archive SHA-256 is **c3f26274b36c837ccf28ffdd2dbf4582941c30b3ee70a635c6e5b2f87c4727928**.

```powershell
Get-FileHash 'C:\Users\blood\Downloads\MachineLearningCSV.zip' -Algorithm MD5
Get-Content 'C:\Users\blood\Downloads\MachineLearningCSV.md5'
```

## Environment

Verified local environment: Python **3.15.3**, NumPy **2.5.5**, pandas **3.1.2**, scikit-learn **1.10.0**, PyTorch **2.16.0+cpu**, Matplotlib **3.11.2**, JupyterLab **4.7.0**, nbformat **5.11.1**, nbclient **0.11.0**, IPython **9.19.1**. Hardware: Intel Family 6 Model 154 CPU; no GPU was used. Use a Python environment that supports these exact package versions.

```powershell
python -m pip install 'numpy==2.5.5' 'pandas==3.1.2' 'scikit-learn==1.10.0' 'torch==2.16.0' 'matplotlib==3.11.2' 'jupyterlab==4.7.0' 'nbformat==5.11.1' 'nbclient==0.11.0' 'ipython==9.19.1'
jupyter lab
```

Open `task1.ipynb`, then Tasks 2 through 6, and run every cell top to bottom. For command-line execution, run `jupyter nbconvert --to notebook --execute --inplace task1.ipynb` and repeat for each subsequent task. Seeds: split and baselines **42**; MLP **11, 42, 73**. Task 2 saves the split manifest and arrays; Tasks 3 and 4 save fitted models; Tasks 5 and 6 read those artifacts. Task 3 uses a stratified 300,000-row training subsample for hyperparameter tuning and the full training set for final fitting. On this CPU, Task 4 took about 15 minutes; allow roughly 20-30 minutes for the complete sequence, depending on storage and CPU speed. Several GB of free RAM are needed.

## Submission

The notebooks provide computational evidence, but the assignment also requires an English 4-6-page IEEE-style PDF report, screenshots that show code, output and execution count, numbered figures and tables, Git contribution evidence, and disclosure of any permitted AI use. Prepare those separately. Disclose AI assistance only if the instructor has announced that it is allowed for this assignment.
