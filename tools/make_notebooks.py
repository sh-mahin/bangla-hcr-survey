"""Writes the two Kaggle notebooks. Each one contains its script, so it runs on its own."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def write(path, cells):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"cell{i}"
    nbf.write(nb, path)


def script_cell(path):
    return code("%%writefile " + path.split("/")[-1] + "\n" + open(path).read())


write("paper1_fusionnet/fusionnet_kaggle.ipynb", [
    md("# FusionNet on NumtaDB\n"
       "Paper: Hossen & Ullah, *Informatica* 49 (2025) 787-800. Paper's test accuracy: **96.27%**.\n\n"
       "**Setup:** Add Input, search `NumtaDB: Bengali Handwritten Digits` (BengaliAI/numta). "
       "Then choose *Save Version > Save & Run All* so it runs without the page being open."),
    script_cell("paper1_fusionnet/fusionnet.py"),
    md("## Quick check on 2,000 images\nIf this cell fails, fix it before the long runs."),
    code("DATA = '/kaggle/input'\n"
         "!python -u fusionnet.py --numtadb $DATA --features hoglbp --knn-column oof --limit 2000 --epochs 2 --out check"),
    md("## Full runs\n"
       "1. `cnn label`: the authors' notebook as released\n"
       "2. `hoglbp label`: the features the paper describes, same training column\n"
       "3. `hoglbp oof` and 4. `cnn oof`: training column corrected\n"
       "5. `hoglbp none`: without the KNN step"),
    code("import os\nos.makedirs('logs', exist_ok=True)\n"
         "for features, column in [('cnn','label'), ('hoglbp','label'), ('hoglbp','oof'), ('cnn','oof'), ('hoglbp','none')]:\n"
         "    print('=====', features, column, flush=True)\n"
         "    !python -u fusionnet.py --numtadb $DATA --features $features --knn-column $column > logs/numtadb_{features}_{column}_seed42.log 2>&1\n"
         "    !tail -n 25 logs/numtadb_{features}_{column}_seed42.log"),
    md("## Results next to the paper"),
    code("import glob, json, pandas as pd\n"
         "rows = [json.load(open(f)) for f in glob.glob('results/*.json')]\n"
         "table = pd.DataFrame(rows)[['features','knn_column','cv_mean','test_accuracy','test_macro_f1','knn_alone_test_accuracy','final_equals_knn_guess','minutes']]\n"
         "print('Paper: cross-validation 0.9987, test 0.9627, macro F1 0.9627')\ntable.round(4)"),
    code("!zip -rq fusionnet_output.zip results logs && ls -la fusionnet_output.zip"),
])

write("paper2_vashanet/vashanet_kaggle.ipynb", [
    md("# VashaNet on BanglaLekha-Isolated (50 basic characters)\n"
       "Paper: Raquib et al., *Machine Learning with Applications* 17 (2024) 100568. "
       "Paper's test accuracy: **94.60%** (own data) and **94.43%** (CMATERdb 3.1.2).\n\n"
       "**Setup:** Settings > Accelerator > GPU. Add Input, search `BanglaLekha-Isolated` and pick a copy "
       "whose class folders are named 1 to 84. Then *Save Version > Save & Run All*."),
    script_cell("paper2_vashanet/vashanet.py"),
    md("## Look at the data first\n"
       "One image from each of folders 1-50. They must be the 50 basic characters: 11 vowels, then 39 consonants. "
       "If digits or compound characters appear, this copy uses other folder numbers: pick another one."),
    code("import os, glob, cv2, matplotlib.pyplot as plt\nfrom vashanet import find_class_roots\n"
         "DATA = '/kaggle/input'\nroot = find_class_roots(DATA)[0]\n"
         "fig, axes = plt.subplots(5, 10, figsize=(12, 6))\n"
         "for c, ax in enumerate(axes.flat, 1):\n"
         "    ax.imshow(cv2.imread(sorted(glob.glob(f'{root}/{c}/*'))[0], 0), cmap='gray'); ax.set_title(c); ax.axis('off')\n"
         "plt.show()"),
    md("## Quick check"),
    code("!python -u vashanet.py --data $DATA --per-class 20 --epochs 2 --out check | tail -n 30"),
    md("## Paper's scale: 115 images per class, 50 epochs, three random seeds\n"
       "The test set has only 575 images, so one run can be off by about 2 points. Three seeds show the spread."),
    code("os.makedirs('logs', exist_ok=True)\n"
         "for seed in (1, 2, 3):\n"
         "    !python -u vashanet.py --data $DATA --seed $seed > logs/banglalekha_115perclass_seed{seed}.log 2>&1\n"
         "    !tail -n 30 logs/banglalekha_115perclass_seed{seed}.log"),
    md("## More data: 1,000 images per class, 15 epochs\nShows whether the gap to the paper comes from the small training set."),
    code("!python -u vashanet.py --data $DATA --per-class 1000 --epochs 15 > logs/banglalekha_1000perclass_seed1.log 2>&1\n"
         "!tail -n 30 logs/banglalekha_1000perclass_seed1.log"),
    md("## Results next to the paper"),
    code("import json, pandas as pd\n"
         "rows = [json.load(open(f)) for f in sorted(glob.glob('results/*.json'))]\n"
         "print('Paper (own data / CMATERdb): test accuracy 0.9460 / 0.9443, F1 0.9462 / 0.9374')\n"
         "pd.DataFrame(rows)[['per_class','seed','epochs','n_test','train_accuracy','val_accuracy','test_accuracy','test_f1','minutes']].round(4)"),
    code("!zip -rq vashanet_output.zip results logs && ls -la vashanet_output.zip"),
])
