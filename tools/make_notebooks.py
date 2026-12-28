"""Writes the two Colab notebooks. Each one contains its script, so it runs on its own."""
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


MOUNT = """# Results are kept in your Google Drive, so a disconnect does not delete them
import os
from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/bangla_hcr/%s'
os.makedirs(OUT + '/results', exist_ok=True)
os.makedirs(OUT + '/logs', exist_ok=True)"""

RESUME = ("**If Colab disconnects:** open the notebook again and choose *Runtime > Run all*. "
          "Finished runs are skipped. Keep this tab open while it runs.")

write("paper1_fusionnet/fusionnet_colab.ipynb", [
    md("# FusionNet on NumtaDB\n"
       "Paper: Hossen & Ullah, *Informatica* 49 (2025) 787-800. Paper's test accuracy: **96.27%**.\n\n"
       "**Start:** *Runtime > Run all*, then allow Google Drive access. No GPU and no Kaggle account needed.\n\n" + RESUME),
    code(MOUNT % "fusionnet"),
    script_cell("paper1_fusionnet/fusionnet.py"),
    md("## Get NumtaDB\nAbout 2 GB. Skipped when the prepared images are already in Drive."),
    code("CACHE = OUT + '/cache'\nos.makedirs(CACHE, exist_ok=True)\nDATA = '/content/not-needed'\n"
         "if not os.path.exists(CACHE + '/numtadb_28x28.npz'):\n"
         "    import kagglehub\n"
         "    DATA = kagglehub.dataset_download('BengaliAI/numta')\n"
         "print(DATA)"),
    md("## Quick check on 2,000 images\nThe next cell stops here if this fails."),
    code("!python -u fusionnet.py --numtadb $DATA --cache $CACHE --features hoglbp --knn-column oof --limit 2000 --epochs 2 --out check\n"
         "assert os.path.exists('check/numtadb_hoglbp_oof_seed42.json'), 'Quick check failed: read the error above'"),
    md("## Full runs\n"
       "1. `cnn label`: the authors' notebook as released\n"
       "2. `hoglbp label`: the features the paper describes, same training column\n"
       "3. `cnn oof` and 4. `hoglbp oof`: training column corrected\n"
       "5. `hoglbp none`: without the KNN step\n\n"
       "The second and fourth runs are the slow ones: KNN compares every pair of images. Their KNN results are saved and reused."),
    code("for features, column in [('cnn','label'), ('hoglbp','label'), ('cnn','oof'), ('hoglbp','oof'), ('hoglbp','none')]:\n"
         "    name = f'numtadb_{features}_{column}_seed42'\n"
         "    if os.path.exists(f'{OUT}/results/{name}.json'):\n"
         "        print(name, 'already done')\n"
         "        continue\n"
         "    print('=====', name, flush=True)\n"
         "    !python -u fusionnet.py --numtadb $DATA --cache $CACHE --features $features --knn-column $column --out $OUT/results 2>&1 | tee -a $OUT/logs/{name}.log | grep -E 'fold|accuracy:|Error|images:'"),
    md("## Results next to the paper"),
    code("import glob, json, pandas as pd\n"
         "rows = [json.load(open(f)) for f in glob.glob(OUT + '/results/*.json')]\n"
         "table = pd.DataFrame(rows)[['features','knn_column','cv_mean','test_accuracy','test_macro_f1','knn_alone_test_accuracy','final_equals_knn_guess','minutes']]\n"
         "print('Paper: cross-validation 0.9987, test 0.9627, macro F1 0.9627')\n"
         "print(len(rows), 'of 5 runs finished')\ntable.round(4)"),
    code("!cd $OUT && zip -rq /content/fusionnet_output.zip results logs\n"
         "from google.colab import files\nfiles.download('/content/fusionnet_output.zip')"),
])

ZIP_URL = ("https://data.mendeley.com/public-files/datasets/hf6sf8zrkc/files/"
           "ffe73a3a-5999-4ad2-970f-3e14c141cdb1/file_downloaded")
SHA256 = "df8a78b7a9eaf33ff776b12094a887229b9c3064b8c9600e9c63c2a12a1cf32a"

write("paper2_vashanet/vashanet_colab.ipynb", [
    md("# VashaNet on BanglaLekha-Isolated (50 basic characters)\n"
       "Paper: Raquib et al., *Machine Learning with Applications* 17 (2024) 100568. "
       "Paper's test accuracy: **94.60%** (own data) and **94.43%** (CMATERdb 3.1.2).\n\n"
       "**Start:** *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all* and allow Google Drive access.\n\n"
       + RESUME + " A run that was cut off continues from its last finished epoch."),
    code("import tensorflow as tf\n"
         "assert tf.config.list_physical_devices('GPU'), 'No GPU: Runtime > Change runtime type > T4 GPU'"),
    code(MOUNT % "vashanet"),
    script_cell("paper2_vashanet/vashanet.py"),
    md("## Get BanglaLekha-Isolated\n"
       "The official copy (188 MB, CC BY 4.0) from https://data.mendeley.com/datasets/hf6sf8zrkc/2. "
       "The checksum proves that the file is complete and is the published one.\n\n"
       "If the download fails, download the zip from that page by hand and put it in Drive as `bangla_hcr/BanglaLekha-Isolated.zip`."),
    code("import hashlib, zipfile\n"
         "ZIP = '/content/drive/MyDrive/bangla_hcr/BanglaLekha-Isolated.zip'\n"
         f"URL = '{ZIP_URL}'\n"
         f"SHA256 = '{SHA256}'\n"
         "def complete():\n"
         "    return os.path.exists(ZIP) and hashlib.sha256(open(ZIP, 'rb').read()).hexdigest() == SHA256\n"
         "if not complete():\n"
         "    !curl -L --fail --retry 3 -o $ZIP $URL\n"
         "assert complete(), 'Download failed: see the note above this cell'\n"
         "DATA = '/content/data'\n"
         "if not os.path.exists(DATA):\n"
         "    zipfile.ZipFile(ZIP).extractall(DATA)"),
    md("## Look at the data first\nOne image from each of folders 1-50: 11 vowels, then 39 consonants."),
    code("import glob, cv2, matplotlib.pyplot as plt\nfrom vashanet import find_class_roots\n"
         "root = find_class_roots(DATA)[0]\n"
         "fig, axes = plt.subplots(5, 10, figsize=(12, 6))\n"
         "for c, ax in enumerate(axes.flat, 1):\n"
         "    ax.imshow(cv2.imread(sorted(glob.glob(f'{root}/{c}/*.png'))[0], 0), cmap='gray'); ax.set_title(c); ax.axis('off')\n"
         "plt.show()"),
    md("## Runs\n"
       "**Paper's scale:** 115 images per class, 50 epochs, three random seeds. The test set has only 575 images, "
       "so one run can be off by about 2 points. Three seeds show the spread.\n\n"
       "**More data:** 1,000 images per class, 15 epochs. Shows whether the gap to the paper comes from the small training set."),
    code("runs = [(115, 50, 1), (115, 50, 2), (115, 50, 3), (1000, 15, 1)]\n"
         "for per_class, epochs, seed in runs:\n"
         "    name = f'banglalekha_{per_class}perclass_seed{seed}'\n"
         "    if os.path.exists(f'{OUT}/results/{name}.json'):\n"
         "        print(name, 'already done')\n"
         "        continue\n"
         "    print('=====', name, flush=True)\n"
         "    !python -u vashanet.py --data $DATA --per-class $per_class --epochs $epochs --seed $seed --out $OUT/results 2>&1 | tee -a $OUT/logs/{name}.log | grep -E 'Epoch|step|test_accuracy|Error|loaded'"),
    md("## Results next to the paper"),
    code("import json, pandas as pd\n"
         "rows = [json.load(open(f)) for f in sorted(glob.glob(OUT + '/results/*.json'))]\n"
         "print('Paper (own data / CMATERdb): test accuracy 0.9460 / 0.9443, F1 0.9462 / 0.9374')\n"
         "print(len(rows), 'of', len(runs), 'runs finished')\n"
         "pd.DataFrame(rows)[['per_class','seed','epochs','n_test','train_accuracy','val_accuracy','test_accuracy','test_f1','minutes']].round(4)"),
    code("!cd $OUT && zip -rq /content/vashanet_output.zip results logs -x '*checkpoint_*'\n"
         "from google.colab import files\nfiles.download('/content/vashanet_output.zip')"),
])
