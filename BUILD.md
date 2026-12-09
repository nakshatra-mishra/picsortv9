# PIC_SORT 1.6: set up, run, and build an .exe

PIC_SORT organizes copies of your photos into albums, finds the people in them, and keeps everything on your own computer. This guide covers three things: running it from source on any Windows PC, building a double-click `PIC_SORT.exe`, and carrying your album names and people to a new computer.

Every command below is for **Windows PowerShell**. Copy one block at a time.

---

## 1. What is in this folder

| File | What it is |
|---|---|
| `app.py` | The window (user interface) and the bridge to the engine. |
| `engine.py` | Everything else: sorting, faces, albums, undo, duplicate finding, settings. |
| `BUILD.md` | This guide. |

These are created automatically the first time PIC_SORT runs:

| Where | What it holds |
|---|---|
| `settings.json` next to `app.py` (or next to `PIC_SORT.exe`) | Your album names, people names and options. It stays with the app, so it survives updates and moves to a new PC with the folder. |
| `models\` next to `app.py` (or `PIC_SORT.exe`) | The AI model files (about 1.1 GB) after you download them. |
| `%LOCALAPPDATA%\PIC_SORT\` | Face data, the photo index (`embeddings.db`), undo history and the log (`sorter.log`). |
| Your library folder (default `Pictures\PIC_SORT`) | The organized photo copies. Your original photos are never moved or changed. |

No path in the code points at one particular computer. Folders are found relative to the app (or the `.exe`), or from Windows locations such as `%LOCALAPPDATA%` and `%USERPROFILE%`. That is why the same two files work on any PC and inside an `.exe`.

---

## 2. What is new in 1.6

- **Rename albums.** Right-click an album → *Rename album and folder…*. The shown name and the folder on disk both change. The album keeps its internal ID, so what it has learned, its pin and its cover stay with it. Undo puts everything back.
- **"This person is in N photos."** After organizing, a card shows faces of anyone who appears in 2 or more photos and isn't in People yet. Type a name and choose *Add to People*, or *Dismiss*. If you type the name of someone already in People, the photos are added to that person instead.
- **Preview before moving.** Moving photos (Move… or drag onto an album) first shows the photos, where they come from, the destination folder, and a *Move* button.
- **Undo right away.** After each change, a small bar at the bottom offers *Undo*. Ctrl+Z works too.
- **Merge** albums (*Merge into another album…*) and people (open a person → *Same person as* → *Merge into them…*). Both can be undone.
- **Already-scanned photos are skipped quickly.** Unchanged files are not read again (a rescan of 5 photos went from 31 s to 0.1 s).
- **Duplicate and similar-photo finder** runs after each scan that adds photos. Results are in *Review copies*.
- **One `settings.json`** next to the app (details in section 7).
- **First-run model check.** If the AI model files are missing, PIC_SORT explains it and offers a verified *Download* instead of failing. Models are checked every time the app starts. *Settings → Your library* shows one line, **AI models: ready ✓**, or a *Download* button if something is missing. (The old *Offline readiness* section is gone.)
- **Learning albums.** An album learns from the photos you put in it, and later scans put similar photos into it by themselves. See section 2a.
- **Readable Task details.** *Details* in the task bar now shows a short summary (photos checked, added, where they went), a list of photos that had a problem with what happened to each, and a *Try again* button. The raw report is still there under *Technical details*.

### 2a. Learning albums

You make an album such as "My colleagues in office" from photos you pick. From then on, scans put new photos like those into it.

**Make one (any of these):**

1. Select photos in the gallery, then click **Make album…** in the selection bar, or right-click → **Make album from these…**. Type a name and click *Make album*. The photos move into the new album.
2. Make a folder yourself in File Explorer inside your library and put photos in it. PIC_SORT notices it and asks **"Make it a learning album?"** (on *All photos*, and under *Albums → Folders you made yourself*).
3. Any existing album learns too, once it has enough photos that **you** put there (moved in, dropped into its folder, or accepted).

**How it learns.** An album needs at least **5 photos you chose**. Nothing is retrained and no new model is downloaded. Each album remembers the image fingerprint (OpenCLIP) and the faces (SFace) of its example photos. A new photo is compared with them: does it look like them, are the same people in it, was it taken on the same day (camera date only).

**What happens to new photos:**

- **Sure matches** go straight into the album. Undo puts them back.
- **Unsure matches** wait for you. The album shows a number in the sidebar and a **Review N photos** button.
- Photos the album put in by itself are **not** examples until you accept them, so one wrong guess can't pull in more wrong guesses.

**Review tray.** Each photo shows why it was suggested (for example "Someone from this album is in it · Looks very like your examples"). Click ✓ Yes or ✗ No, or use the keyboard: **→** yes, **←** no, **↑ ↓** to move, **Enter** to save. ✓ All and ✗ All mark everything. ✗ teaches the album "not this"; if the album had put that photo in itself, it moves back.

**The album panel** (open the album):

- **About:** the people the album keeps seeing (with their face) and what its photos look like. Click **×** on a person if the album is not about them, or on *Looks like* to match on people only.
- **Only sure matches ↔ Catch more:** how strict this album is.
- **Learn from this album:** turn learning off for one album.
- **Also match by the album's name:** albums made from photos match only by learning. Turn this on to also use the name and description, like normal albums.
- **Look for more:** checks your whole library again, including photos you dropped into the album's folder in File Explorer.
- **Use the N photos here as examples:** for albums that already had photos sorted in by name.

Moving a photo out of an album with *Move…* also teaches it "not this".

---

## 3. Set up on a new Windows PC (run from source)

### Step 1: Install Python 3.12 (64-bit)

```powershell
winget install -e --id Python.Python.3.12
```

Or use the installer from python.org and tick **"Add python.exe to PATH"**. Close PowerShell, open it again, then check:

```powershell
py -3.12 --version
```

### Step 2: Make sure WebView2 is installed

It is already part of Windows 11. On Windows 10, or if the window stays blank:

```powershell
winget install -e --id Microsoft.EdgeWebView2Runtime
```

### Step 3: Put the app folder somewhere

Copy this whole folder (`app.py`, `engine.py`, `BUILD.md`, and `settings.json` if you have one) to, for example, `C:\PIC_SORT`.

A folder **outside OneDrive** is a good idea. Otherwise OneDrive will try to sync about 1 GB of model files.

### Step 4: Create a virtual environment (outside the app folder)

```powershell
py -3.12 -m venv C:\venvs\picsort
```

```powershell
C:\venvs\picsort\Scripts\python.exe -m pip install --upgrade pip
```

### Step 5: Install PyTorch (choose ONE)

With an NVIDIA graphics card (faster):

```powershell
C:\venvs\picsort\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

Without an NVIDIA card (CPU only, smaller):

```powershell
C:\venvs\picsort\Scripts\python.exe -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

### Step 6: Install the other packages

These are the exact versions this release was tested with:

```powershell
C:\venvs\picsort\Scripts\python.exe -m pip install open_clip_torch==4.2.2 transformers==4.57.3 timm==1.0.31 huggingface_hub==0.36.2 tokenizers==0.22.2 safetensors==0.8.0 opencv-python==4.10.0.84 pillow==13.0.0 pillow_heif==1.9.0 pywebview==6.2.1 numpy==2.5.4 scikit-learn==1.9.1 scipy==1.18.1 ftfy==6.3.1 regex==2026.12.2 tqdm==4.70.1 requests==2.34.2
```

### Step 7: Check the installation

```powershell
C:\venvs\picsort\Scripts\python.exe -c "import torch, open_clip, transformers, cv2, webview; print('torch', torch.__version__, '| NVIDIA GPU:', torch.cuda.is_available())"
```

### Step 8: Run PIC_SORT

```powershell
C:\venvs\picsort\Scripts\python.exe C:\PIC_SORT\app.py
```

### Step 9: Get the AI models (first start only)

If the model files are missing, PIC_SORT shows **"One more step: the AI models"**. You have three options:

1. **Download.** Click *Download*. The files come from Hugging Face and GitHub, about 1.1 GB in total. Each file is checked against its published SHA-256 checksum before it is used. They are saved in `models\` next to the app.
2. **Copy.** If another PC already has them, copy that PC's `models` folder next to `app.py`. You can also copy SmartSort 1.5.1's `%LOCALAPPDATA%\SmartSort\model_assets` folder and rename it to `models`. Then restart PIC_SORT, or choose *Check again* on the models card. *Settings → Your library* should say **AI models: ready ✓**.
3. **Reuse 1.5.1's models on the same PC.** This is automatic. PIC_SORT reads SmartSort 1.5.1's `%LOCALAPPDATA%\SmartSort\model_assets` (read-only) if it exists.

The `models` folder layout is:

```
models\
  model_manifest.json
  openclip\   open_clip_config.json, open_clip_model.safetensors, bpe_simple_vocab_16e6.txt.gz
  florence2\  config.json, model.safetensors, tokenizer files … (optional: photo descriptions)
  faces\      face_detection_yunet_2023mar.onnx, face_recognition_sface_2021dec.onnx
```

---

## 4. Moving to a new PC: keeping your albums and people

1. **Album names, people names, options.** These are in `settings.json`, which travels with the app folder. Copy it along with `app.py` and `engine.py`.
2. **Face references, the photo index, favorites and descriptions.** On the old PC, open *Settings → Keep your library settings → Save metadata backup…*. On the new PC, open *Restore a backup…*.
3. **Your photos.** Copy your library folder. If its path changed, open *Settings → Your library → Locate a moved library…*.
4. **Coming from SmartSort 1.5.1?** Open *Settings → Import earlier version…* and choose `%LOCALAPPDATA%\SmartSort` (the folder that contains `embeddings.db`). Close the old SmartSort window first. A safety backup is made before anything is replaced.

---

## 5. Build `PIC_SORT.exe`

This makes a normal Windows program folder: `PIC_SORT.exe` plus an `_internal` folder. Anyone can run it without installing Python. It is built **outside** the app folder, so the app folder stays just `app.py`, `engine.py` and `BUILD.md`.

### Step 1: Install PyInstaller into the same virtual environment

```powershell
C:\venvs\picsort\Scripts\python.exe -m pip install pyinstaller==6.22.3
```

### Step 2: Go to the app folder

```powershell
Set-Location C:\PIC_SORT
```

### Step 3: Build

Copy the whole block. It is one command; the backticks continue the line.

```powershell
C:\venvs\picsort\Scripts\pyinstaller.exe app.py --name PIC_SORT --onedir --windowed --noconfirm --clean `
  --distpath C:\PIC_SORT_build\dist --workpath C:\PIC_SORT_build\work --specpath C:\PIC_SORT_build `
  --hidden-import transformers.models.florence2.modeling_florence2 `
  --hidden-import transformers.models.florence2.processing_florence2 `
  --hidden-import webview.platforms.edgechromium `
  --hidden-import PIL.AvifImagePlugin `
  --collect-all open_clip --collect-all transformers --collect-all webview --collect-all pillow_heif `
  --collect-data timm --collect-data torch `
  --recursive-copy-metadata transformers --copy-metadata open_clip_torch `
  --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module PySide2 --exclude-module PySide6 --exclude-module matplotlib
```

This takes 10 to 15 minutes. Wait for the line `Build complete!`. Don't open the `.exe` before that line appears, because files are still being copied and it will fail with a "No module named …" error. The result is `C:\PIC_SORT_build\dist\PIC_SORT\PIC_SORT.exe`.

### Step 4: Add the models (recommended)

Copy your `models` folder next to the `.exe`. If you skip this step, the `.exe` offers the download on first start.

```powershell
Copy-Item -Recurse C:\PIC_SORT\models C:\PIC_SORT_build\dist\PIC_SORT\models
```

### Step 5: Keep your names (optional)

To start the `.exe` with your album names, people names and options, copy your `settings.json` next to it:

```powershell
Copy-Item C:\PIC_SORT\settings.json C:\PIC_SORT_build\dist\PIC_SORT\settings.json
```

### Step 6: Run it

```powershell
C:\PIC_SORT_build\dist\PIC_SORT\PIC_SORT.exe
```

To give it to someone, or to put it on another PC, zip the whole `C:\PIC_SORT_build\dist\PIC_SORT` folder. The `.exe` needs the `_internal` folder beside it.

### Notes on the .exe

- **One folder, not one file.** PyTorch is very large. A single-file `.exe` would unpack gigabytes to a temp folder on every start.
- **Size.** It is about 4.3 GB with NVIDIA (CUDA) PyTorch, before you add the models. That figure comes from a test build of this exact command. With CPU PyTorch it is much smaller. The size comes from PyTorch, not from PIC_SORT.
- **If the window never appears.** Rebuild with `--console` instead of `--windowed`, then run it from PowerShell to see the error. Startup errors are also shown in a message box.
- **Read-only install folders.** If the program folder is read-only (for example inside `C:\Program Files`), PIC_SORT automatically keeps `settings.json` and the models under `%LOCALAPPDATA%\PIC_SORT\` instead.

---

## 6. Updating to a newer PIC_SORT later

Replace `app.py` and `engine.py`, or the built program folder. Keep `settings.json` and `models\`. Everything in `%LOCALAPPDATA%\PIC_SORT` is kept automatically.

---

## 7. settings.json reference

Close PIC_SORT before editing it by hand. Rename albums and people **inside the app**, so the folders on disk and the database stay in step. If the file ever becomes unreadable, PIC_SORT keeps a copy named `settings.json.unreadable-<time>` and starts with defaults.

```json
{
  "settings_version": 1,
  "data_folder": "",
  "models_folder": "models",
  "extra_model_folders": [],
  "strict_offline": true,
  "output_folder": "%USERPROFILE%/Pictures/PIC_SORT",
  "new_people": { "enabled": true, "min_photos": 2, "similarity": 0.45 },
  "duplicates": { "find_similar_after_scan": true },
  "category_names": { "portraits": { "name": "Best Portraits", "folder": "Best Portraits" } },
  "people": { "b2abf645bf8f4678b69023ddc3ff3543": "Aai" },
  "learning_albums": { "my_colleagues_in_office": { "enabled": true, "strictness": 50, "ignore_look": false, "text_matching": false } }
}
```

| Key | Meaning |
|---|---|
| `data_folder` | Where face data and the photo index live. Empty means `%LOCALAPPDATA%\PIC_SORT`. You can use a path relative to the app folder, or `%VARIABLES%`. |
| `models_folder` | Where downloaded models are saved. The default `models` means next to the app. |
| `extra_model_folders` | More folders to look in for model files (read only). |
| `strict_offline` | `true`: nothing is downloaded unless you click *Download*. |
| `output_folder` | Your library folder. It is stored with `%USERPROFILE%`, so it works for any Windows user name. |
| `new_people.enabled` | Show the "This person is in N photos" card. |
| `new_people.min_photos` | How many different photos someone must appear in before they are suggested (2–50). This can also be set in *Settings*. |
| `new_people.similarity` | How alike faces must be to count as the same person (0.30–0.80). Higher is stricter. |
| `duplicates.find_similar_after_scan` | Look for similar copies after each scan that adds photos. |
| `category_names` | Album ID → shown name and folder. This is written by *Rename album* in the app; there is no need to edit it. |
| `people` | Person ID → name. You may correct a name here while the app is closed. It is applied at the next start. |
| `learning_albums` | Album ID → learning options, written by the album panel (section 2a). `enabled`: the album learns. `strictness`: 0 = only sure matches, 100 = catch more. `ignore_look`: match on people only. `text_matching`: also sort by the album's name and description. An album that is not listed learns with the defaults (`true`, `50`, `false`, `true`). What each album learned from (its example photos and the photos you said no to) is in the photo index in the data folder, not here. |
| other keys | Window preferences such as theme, sidebar width and advanced scan settings. |

---

## 8. Optional environment variables (for testing)

| Variable | Effect |
|---|---|
| `PIC_SORT_SETTINGS` | Full path of a different `settings.json` to use. |
| `SMARTSORT_DATA_DIR` | An absolute folder to use instead of `%LOCALAPPDATA%\PIC_SORT`. The name is kept from 1.5.1 for compatibility. |

For example, to try PIC_SORT with a throwaway settings file and data folder:

```powershell
$env:PIC_SORT_SETTINGS = "C:\PIC_SORT_test\settings.json"; $env:SMARTSORT_DATA_DIR = "C:\PIC_SORT_test\data"; C:\venvs\picsort\Scripts\python.exe C:\PIC_SORT\app.py
```

---

## 9. Troubleshooting

| Problem | What to do |
|---|---|
| "One more step: the AI models" appears every time | Click *Download*, or copy a `models` folder next to the app and choose *Check again*. |
| A learning album doesn't pick up new photos | Open the album. It needs 5 photos you chose (the panel says how many more). Move the slider toward *Catch more*, or click *Look for more*. |
| A learning album takes photos it shouldn't | Open *Review*, mark them ✗, or move the slider toward *Only sure matches*. Click × on a person in *About* if the album is not about them. |
| Download fails (firewall or offline PC) | Copy the `models` folder from a PC that has it (section 3, step 9). |
| The window is blank or does not open | Install WebView2 (section 3, step 2). |
| "CUDA was selected but is unavailable" | Set *Settings → Advanced → Compute device* to *Automatic*, or install the CPU build of PyTorch. |
| Something else | Look at `%LOCALAPPDATA%\PIC_SORT\sorter.log`, and at *Details* in the task bar inside the app. |
