# Review image sources in FiftyOne

[Run the example notebook](../examples/fiftyone.ipynb) to score ten images, sort them by score and check that two controls stay untouched. All images are drawn locally with Pillow.

## Set up the plugin

From the root of a local checkout of [raiw-source-classify](https://github.com/wiltodelta/raiw-source-classify), use a fresh Python 3.11 environment. In a POSIX shell, point FiftyOne at a temporary plugin directory for this session.

```bash
python -m pip install fiftyone==1.22.1 raiw-source-classify==0.13.0 pillow==13.0.0 jupyterlab
export FIFTYONE_PLUGINS_DIR="$(mktemp -d)"
cp -R fiftyone_plugin "$FIFTYONE_PLUGINS_DIR/"
jupyter lab examples/fiftyone.ipynb
```

Use the kernel from the same environment. The first classification may download model weights. For offline inference, set `RAIW_SOURCE_CLASSIFY_WEIGHTS` to the local `multi-provider-source-v12.npz` path before launching Jupyter. If registration fails, check that the plugin directory contains `fiftyone_plugin/fiftyone.yml` and restart the kernel.

## Score a view in the App

1. Start with an image dataset. Choose a fresh prefix if earlier results must survive. Predeclare the optional version field before opening the App. FiftyOne can fail to infer a type when the first version is missing.

   ```python
   import fiftyone as fo

   if "raiw_version" not in dataset.get_field_schema():
       dataset.add_sample_field("raiw_version", fo.StringField)
   session = fo.launch_app(dataset)
   ```

2. Filter the grid to the samples you want. Find **RAIW: Classify AI image source (CPU)** in the operators menu. Keep **Run on current view only** checked. Unchecking it scores the entire dataset. A selection alone does not define the view.
3. Use **Sample field prefix** `raiw` and run the operator. If you change the prefix, use the same prefix for the version field above and in the query below. The operator saves fields as it iterates. An interrupted run can leave partial results.

| Default field | Meaning |
| --- | --- |
| `raiw_prob` | Synthetic probability from 0 to 1. The separate batch script uses `raiw_probability`. |
| `raiw_synthetic` | Boolean classification decision. |
| `raiw_provider` | Source label. Treat `unknown` as unresolved. |
| `raiw_version` | Version subfamily when available. May be empty. |

## Inspect unresolved predictions

```python
from fiftyone import ViewField as F

scored = dataset.exists("raiw_prob").sort_by("raiw_prob", reverse=True)
review = scored.match((F("raiw_synthetic") == True) & (F("raiw_provider") == "unknown"))
session.view = review if len(review) else scored
```

An empty review queue means no scored image met both conditions. Inspect the source files before making a decision. These predictions cannot establish authorship or verify a watermark.

## Reproduce the screenshots

Run the notebook through the review query. In a new cell, open the ranked view in a browser with an available local port.

```python
import socket

with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]

session = fo.launch_app(view=ranked, remote=True, address="127.0.0.1", port=port)
display(f"http://127.0.0.1:{port}")
```

Use a fresh browser profile at 1440 × 900, 100% zoom and the dark theme. Dismiss the Enterprise prompt if present. Wait for all ten thumbnails and the sample count. The dataset suffix varies by run.

![Ten landscapes in the score view sorted by descending probability](sorted.png)

Check `raiw_prob` and `raiw_provider` under **Primitives**. Move the pointer off the grid and wait for both values on every card. The badges round the scores. The notebook shows more precision.

![The same view with provider and probability badges on every sample](grid.png)

Close the tab, then follow the notebook cleanup steps.
