"""The repository map the release is planned under.

One HF project per vertical, plus one for the image store and one for the metadata that
carries the catalog. The launcher reads the real URLs from the manifest; these are the
placeholders the publisher, the docs and the tests use until the projects exist, and they
are what `symtrs get --list` shows for a release that publishes its repo map.

Splitting the projects this way is what makes "pull only what you need" true at the
repository level too: choosing depth fetches the depth tables, the shared views those tables
point at, and metadata - not the super-resolution or translation projects.
"""

from __future__ import annotations

from typing import Dict

#: The key whose repo carries `symtrs-hub.json`. It is also the group that is always pulled
#: with a vertical (see `default_groups` in the manifest), so the catalog is never a
#: separate download from the data documentation.
CATALOG_REPO_KEY = "metadata"

#: Defaults for the published release. The real multi-shard map (four views projects, one
#: table project per task, one models project) lives in `symtrs-hub.json`; this map is what
#: the tests and the docs use when they need a stable key -> repo pair.
PLACEHOLDER_REPOS: Dict[str, Dict[str, str]] = {
    "metadata": {"repo": "safouaneelg/SyMTRS-v2", "type": "dataset"},
    "views": {"repo": "safouaneelg/SyMTRS-v2-views-train-a", "type": "dataset"},
    "depth": {"repo": "safouaneelg/SyMTRS-v2-depth", "type": "dataset"},
    "sr": {"repo": "safouaneelg/SyMTRS-v2-super_resolution", "type": "dataset"},
    "segmentation": {"repo": "baptiste-lucas/SyMTRS-v2-segmentation", "type": "dataset"},
    "night_translation": {"repo": "baptiste-lucas/SyMTRS-v2-translation", "type": "dataset"},
    "shadow_removal": {"repo": "baptiste-lucas/SyMTRS-v2-shadow_removal", "type": "dataset"},
    "models-depth": {"repo": "safouaneelg/SyMTRS-v2-models", "type": "model"},
    "models-sr": {"repo": "safouaneelg/SyMTRS-v2-models", "type": "model"},
    "models-segmentation": {"repo": "safouaneelg/SyMTRS-v2-models", "type": "model"},
    "models-night_translation": {
        "repo": "safouaneelg/SyMTRS-v2-models",
        "type": "model",
    },
    "models-shadow_removal": {
        "repo": "safouaneelg/SyMTRS-v2-models",
        "type": "model",
    },
}

#: The default catalog repo (`symtrs get` with no --mirror/--repo).
DEFAULT_CATALOG_REPO = PLACEHOLDER_REPOS[CATALOG_REPO_KEY]["repo"]

#: The repos a full install of one vertical touches, for docs and for `--list` hints.
VERTICAL_REPOS = {
    "depth": ("depth", "models-depth"),
    "segmentation": ("segmentation", "models-segmentation"),
    "domain_adapt": ("night_translation", "models-night_translation"),
    "shadow_removal": ("shadow_removal", "models-shadow_removal"),
    "superresolution": ("sr", "models-sr"),
}


def repo_url(repo: str, repo_type: str = "dataset") -> str:
    """The browser URL for one repository, for the catalogue and the TUI footer."""
    prefix = "datasets/" if repo_type == "dataset" else ""
    return f"https://huggingface.co/{prefix}{repo}"


__all__ = [
    "CATALOG_REPO_KEY",
    "DEFAULT_CATALOG_REPO",
    "PLACEHOLDER_REPOS",
    "VERTICAL_REPOS",
    "repo_url",
]
