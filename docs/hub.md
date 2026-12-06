# The release map and `symtrs get`

The release is split across several Hugging Face projects: the catalog and `metadata/`, one
per task vertical, four disjoint image-store shards, and one model project. `symtrs` with no
subcommand opens the launcher; `symtrs get` is the same selection without a terminal.

The launcher is a **downloader, not a formatter**. It copies every file to the repo-relative
path the manifest and tables name. It never renames, links, converts or re-lays-out the
dataset; the release format is the maintainer's, and downloading it is a copy. The current
release is **task-first**: `metadata/`, `tasks/`, and `views/<split>/loc<NNN>/`, the
hierarchy figure's tree. The loaders also accept the older flat `<split>/rgb_day` capture
tree; the launcher copies either layout unchanged.

## Repository map

The real URLs live in `symtrs-hub.json`; change them there, not in code. The published
SyMTRS-v2 release uses:

| key | project | holds | default |
| --- | --- | --- | --- |
| `metadata` | `https://huggingface.co/datasets/safouaneelg/SyMTRS-v2` | `symtrs-hub.json`, `metadata/views.parquet`, `camera.json`, `classes.json`, `legacy_paths.parquet` | **auto** |
| `views-train-a` | `https://huggingface.co/datasets/safouaneelg/SyMTRS-v2-views-train-a` | `views/train/loc000`–`loc174` | on demand |
| `views-eval-a` | `https://huggingface.co/datasets/safouaneelg/SyMTRS-v2-views-eval-a` | `views/val/loc350`–`loc386`, `views/test/loc425`–`loc461` | on demand |
| `views-train-b` | `https://huggingface.co/datasets/baptiste-lucas/SyMTRS-v2-views-train-b` | `views/train/loc175`–`loc349` | on demand |
| `views-eval-b` | `https://huggingface.co/datasets/baptiste-lucas/SyMTRS-v2-views-eval-b` | `views/val/loc387`–`loc424`, `views/test/loc462`–`loc499` | on demand |
| `depth` | `https://huggingface.co/datasets/safouaneelg/SyMTRS-v2-depth` | depth task tables | vertical |
| `sr` | `https://huggingface.co/datasets/safouaneelg/SyMTRS-v2-super_resolution` | super-resolution task tables | vertical |
| `segmentation` | `https://huggingface.co/datasets/baptiste-lucas/SyMTRS-v2-segmentation` | segmentation task tables | vertical |
| `night_translation` | `https://huggingface.co/datasets/baptiste-lucas/SyMTRS-v2-translation` | day⇄night task tables | vertical |
| `shadow_removal` | `https://huggingface.co/datasets/baptiste-lucas/SyMTRS-v2-shadow_removal` | shadow-removal task tables | vertical |
| `models` | `https://huggingface.co/safouaneelg/SyMTRS-v2-models` | every paper checkpoint (`depth/<key>/<R>/weights/best.pt`, …) | vertical |

The four `views-*` projects are disjoint location ranges of the one logical image store.
`file_repos` routes each `views/<split>/loc<NNN>/` prefix to the project that holds it; a
publisher enumerates the 500 location directories.

The **catalog** is `symtrs-hub.json` at the root of the `metadata` project (`SyMTRS-v2`).
`metadata` is the one default group: selecting any dataset vertical adds it, because a task
table without the camera/class metadata cannot be interpreted. Models-only pulls do not
create a dataset root.

## Commands

```
symtrs                                  # launcher: pick groups, splits, models; review; download
symtrs get --list                       # repos, groups, models, sizes, what is installed
symtrs get --plan --task depth --resolutions 2048 --splits train,val
symtrs get --preset depth-2048 --data-root /data/SyMTRS --yes
symtrs get --models midas_dpt_hybrid@1024 --models-dir runs/
symtrs get --verify [--repair]
```

`--plan` fetches only the tables needed to price the selection. `--yes` is required in a
non-interactive session; without a TTY the command prints the catalogue rather than hanging.

Selecting `depth/2048` reads the depth project's table, routes `views/...` rows to the view
shards and `metadata/...` to the catalog project, and writes one plan. Selecting
`depth/2048` and `segmentation/2048` fetches shared
`views/<split>/loc<NNN>/rgb_day_2048_*` once; `--plan` shows the bytes that saves.

## `symtrs-hub.json`

```json
{
  "schema": "symtrs-hub/2",
  "release": {
    "name": "SyMTRS", "revision": "v1.0", "commit": "<sha>",
    "layout": "task-first", "views": 20000, "files": 280000, "bytes": 858993459200
  },
  "repos": [
    {"key": "metadata", "repo": "safouaneelg/SyMTRS-v2", "type": "dataset", "revision": "v1.0"},
    {"key": "views-train-a", "repo": "safouaneelg/SyMTRS-v2-views-train-a", "type": "dataset", "revision": "v1.0"},
    {"key": "views-eval-a", "repo": "safouaneelg/SyMTRS-v2-views-eval-a", "type": "dataset", "revision": "v1.0"},
    {"key": "views-train-b", "repo": "baptiste-lucas/SyMTRS-v2-views-train-b", "type": "dataset", "revision": "v1.0"},
    {"key": "views-eval-b", "repo": "baptiste-lucas/SyMTRS-v2-views-eval-b", "type": "dataset", "revision": "v1.0"},
    {"key": "depth", "repo": "safouaneelg/SyMTRS-v2-depth", "type": "dataset", "revision": "v1.0"},
    {"key": "models", "repo": "safouaneelg/SyMTRS-v2-models", "type": "model", "revision": "v1.0"}
  ],
  "file_repos": {
    "metadata/": "metadata",
    "views/train/loc000/": "views-train-a",
    "views/val/loc350/": "views-eval-a",
    "views/test/loc425/": "views-eval-a",
    "views/train/loc175/": "views-train-b",
    "views/val/loc387/": "views-eval-b",
    "views/test/loc462/": "views-eval-b"
  },
  "default_groups": ["metadata"],
  "groups": [
    {
      "id": "depth/2048", "repo": "depth",
      "task": "depth", "variant": "2048",
      "resolution": 2048, "native": true, "label": "depth · 2048",
      "modalities": ["rgb_day", "depth_day"],
      "splits": ["train", "val", "test"],
      "table": "tasks/depth/{split}/2048/table.jsonl.gz",
      "requires": ["metadata"],
      "bytes":       {"train": 0, "val": 0, "test": 0},
      "views":       {"train": 0, "val": 0, "test": 0},
      "table_bytes": {"train": 0, "val": 0, "test": 0}
    }
  ],
  "models": [
    {
      "id": "midas_dpt_hybrid", "task": "depth", "registry_key": "midas_dpt_hybrid",
      "repo": "models",
      "protocol": "relative", "output_space": "disparity", "requires_extra": "timm",
      "files": [
        {"resolution": 2048, "path": "depth/midas_dpt_hybrid/2048/weights/best.pt",
         "bytes": 0, "sha256": "<64 hex>"}
      ]
    }
  ],
  "presets": [
    {"id": "depth-2048", "label": "depth at native resolution",
     "groups": ["metadata", "depth/2048"], "splits": ["train", "val"],
     "models": ["midas_dpt_hybrid"]}
  ]
}
```

The `file_repos` map above is abridged: the publisher writes one prefix per location
directory (`views/train/loc000/` … `views/test/loc499/`), each pointing at the shard that
holds it. The tables are Parquet in the uploaded v2 projects; the launcher's `table` path
names the JSONL.GZ form generated from them.

Rules the loader enforces, each with an error naming the fix:

- `schema` must be `symtrs-hub/2`; another version says to update `symtrs`.
- `release.layout` is `task-first` (the current release: `metadata/`, `tasks/`,
  `views/<split>/loc<NNN>/`) or `flat` (the older `<split>/rgb_day` capture tree). It is
  declarative: the launcher copies paths either way and never converts between them.
- every repo key is unique, has type `dataset` or `model`, and the map includes the
  catalog repo `metadata`.
- `file_repos` prefixes end with `/` and name declared repo keys. A path matching no
  prefix belongs to the repo that declared it (so a table stays with its vertical).
- every group's `repo` is a declared **dataset** repo; every model's `repo` is a declared
  **model** repo.
- `table` contains exactly one `{split}` placeholder.
- every split a group publishes has an entry in `bytes`, `views` and `table_bytes`.
- `requires` and `default_groups` name published groups.
- every model path is repo-relative, uses `/`, and has no `..`.
- `sha256`, when present, is 64 hexadecimal characters.
- preset group/model ids exist.

## Task tables

A table line is one view and the files that task reads from it, at their published dataset
paths:

```json
{"key": "loc000_rot103deg_h01_x-049013_y+035369_z+012230", "split": "train",
 "files": [["views/train/loc000/rgb_day_2048_loc000_….png", 12884901],
           ["views/train/loc000/depth_day_2048_loc000_….exr", 8388608]]}
```

Each vertical repo holds `tasks/<task>/<split>/<variant>/table.jsonl.gz` (the uploaded v2
projects also carry the Parquet form). `<variant>` is `2048|1024|512|256` for depth,
segmentation and shadow removal, `x2|x4|x8` for super-resolution, and `day-night|shadow`
for translation.

## Model repos

Checkpoints are published in one model project (`SyMTRS-v2-models`) in the run layout the
package already reads:

```
<task>/<registry_key>/<resolution>/weights/best.pt
```

The `.pt` carries its own `symtrs` metadata block (task, registry key, resolution, config
and metrics), so `symtrs tables` and `autoloader(…/weights/best.pt)` work with no
conversion.

## What lands on disk

Every selected file is copied to `data_root/<published path>` or
`models_dir/<published path>`, unchanged. Nothing else is written except the lockfile:

```
/data/SyMTRS-v2/
  views/<split>/loc<NNN>/…   copied from the four views-* projects
  tasks/<task>/…             copied from the task vertical's project
  metadata/…                 copied from the catalog project
  .symtrs/install.json       release, repo map, installed groups
```

The lockfile is what makes a partial install legible. `symtrs get --verify` re-reads the
installed tables, checks every file's size, and (for models) its sha256. A destination
holding two releases is refused unless `--allow-mixed-revision` is passed.

## Offline and mirrors

A mirror holds the same multi-repo layout under one directory, named by repo key:

```
mirror/
  metadata/symtrs-hub.json
  metadata/metadata/views.parquet
  views-train-a/views/train/loc000/…
  views-train-b/views/train/loc175/…
  depth/tasks/depth/train/2048/table.jsonl.gz
  models/depth/<key>/<res>/weights/best.pt
```

- `--mirror DIR` reads the catalog from `DIR/metadata/symtrs-hub.json` and files from each
  `DIR/<repo key>/`.
- `--manifest <path>` reads the manifest from a file; files still come from the Hub.
- `--offline` forbids the Hub and therefore requires `--mirror`.

## Publishing checklist (maintainer)

1. Push the image store once, split by location across `SyMTRS-v2-views-train-a`,
   `…-views-eval-a`, `…-views-train-b` and `…-views-eval-b`, at the dataset paths the
   package reads.
2. Write one table per `(task, split, variant)` into that vertical's project and push it
   there (`SyMTRS-v2-depth`, `-super_resolution`, `baptiste-lucas/SyMTRS-v2-segmentation`, …).
3. Push `metadata/` (built by `scripts/build_metadata.py`) and `symtrs-hub.json` to the
   catalog project `SyMTRS-v2`.
4. Push `SyMTRS-v2-models` with a sha256 per checkpoint.
5. Tag every repo with the same release tag and point each `repos[].revision` at it, never
   at `main`.

The publisher scripts are not part of the launcher core yet; the manifest and table formats
above are the contract they must produce. `symtrs/hub/repos.py` holds the placeholder map
they should start from.
