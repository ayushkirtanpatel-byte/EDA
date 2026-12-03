# HOW TO RUN THIS PROJECT — Step by Step (VS Code)

## The good news
This version finds your data files **automatically**, whether they're sitting flat
next to the notebook OR inside a `data/` subfolder. You don't need to match an exact
folder structure anymore — either works.

## Steps

**1. Extract the ZIP.** Keep the files as they came — don't move `customers.csv`
etc. to a random location, but flat or inside `data/` are both fine.

**2. Open the FOLDER in VS Code** — not the file:
- `File → Open Folder…` (Ctrl+K Ctrl+O)
- Select the folder that contains `DataPreprocessing.ipynb`

**3. Select the Python kernel** in the top-right of the notebook (Python 3.x).

**4. Install libraries once** (Terminal → New Terminal):
```
pip install pandas numpy scikit-learn scipy matplotlib seaborn
```

**5. Click "Run All"** (▶▶ icon in the notebook toolbar), or `Ctrl+Shift+P` →
"Run All Cells". This runs every cell top to bottom in order — which matters,
because later cells depend on earlier ones.

That's it. The first code cell will print exactly which file path it found
`customers.csv` at and where outputs will be saved — read that line if you want
to confirm everything's wired up correctly.

---

## If you still get an error
Add a new cell anywhere and run:
```python
import os
print("Current folder:", os.getcwd())
print("Files here:", os.listdir())
print("Files in data/ (if it exists):", os.listdir("data") if os.path.exists("data") else "no data folder")
```
Send me a screenshot of that output plus the exact error — that tells me immediately
what's different about your setup.

## Alternative: plain Python script (no Jupyter needed)
```
python feature_pipeline.py
```
Same auto-detection logic, no notebook/kernel involved at all.
