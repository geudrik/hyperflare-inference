# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Resolve checkpoint aliases, Hugging Face repositories, and local directories against explicit recipes.

A recipe serves any checkpoint of its architecture. Its declared checkpoints are
the pinned defaults that aliases name; a local directory or another Hugging Face
repository replaces them for one invocation.
"""

from collections.abc import Sequence
from contextlib import contextmanager
import contextvars
from dataclasses import dataclass, replace
from difflib import get_close_matches
import hashlib
import json
from pathlib import Path

from ignition.declaration import Checkpoint, Recipe
from ignition.errors import FetchError, UsageError

_ACTIVE_RECIPES: contextvars.ContextVar[tuple[Recipe, ...]] = contextvars.ContextVar(
    "flare_active_recipes", default=()
)


def current_recipes() -> tuple[Recipe, ...]:
    """Return the recipes active in the current CLI invocation context, or an empty tuple."""
    return _ACTIVE_RECIPES.get()


@contextmanager
def active_recipes(recipes: Sequence[Recipe]):
    """Bind `recipes` for the duration of a CLI invocation or test scope."""
    token = _ACTIVE_RECIPES.set(tuple(recipes))
    try:
        yield
    finally:
        _ACTIVE_RECIPES.reset(token)


def snapshot_directory(hub_cache: Path, checkpoint: Checkpoint) -> Path:
    """Resolve a checkpoint's local source or pinned hub-cache directory."""
    if Path(checkpoint.repository).is_absolute():
        return Path(checkpoint.repository)
    hub_cache = Path(hub_cache)
    name = f"models--{checkpoint.repository.replace('/', '--')}"
    exact = hub_cache / name / "snapshots" / checkpoint.revision
    if _snapshot_cached(exact) or not hub_cache.is_dir():
        return exact
    for repository in sorted(hub_cache.iterdir()):
        if repository.name != name and repository.name.casefold() == name.casefold():
            snapshot = repository / "snapshots" / checkpoint.revision
            if _snapshot_cached(snapshot):
                return snapshot
    return exact


_EXLR8_MANIFEST_FORMATS = frozenset(("exlr8-v2-manifest", "exlr8-v4-manifest"))


def _csf_container(snapshot: Path):
    path = snapshot / "manifest.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    return value if isinstance(value, dict) and value.get("schema") == "lil-mxfp4-csf-checkpoint/1" else None


def _csf_stored_bytes(container, snapshot):
    stored = container.get("compressed_weight_file_bytes")
    if type(stored) is not int or stored <= 0:
        raise UsageError(f"{snapshot} has an invalid compressed checkpoint size: {stored!r}")
    return stored


def _exlr8_container(snapshot: Path):
    manifests_dir = snapshot / "manifests"
    if not manifests_dir.is_dir():
        return None
    candidates = sorted(manifests_dir.glob("exlr8-manifest-*.json"))
    if not candidates:
        return None
    manifests = []
    for path in candidates:
        value = json.loads(path.read_text())
        if not isinstance(value, dict) or value.get("format") not in _EXLR8_MANIFEST_FORMATS:
            raise ValueError(f"{path} has an unsupported exlr8 manifest format")
        manifests.append(value)
    return tuple(manifests)


def _exlr8_widths(spec) -> set[int]:
    widths: set[int] = set()
    if isinstance(spec, list):
        for item in spec:
            widths.update(_exlr8_widths(item))
    elif type(spec) is int:
        widths.add(spec)
    return widths


def _exlr8_stored_bytes(manifests, snapshot: Path) -> int:
    vocab = snapshot / "dense" / "exlr8-vocab.safetensors"
    dense_dir = snapshot / "dense"
    experts_dir = snapshot / "experts"
    dense_files = sorted(dense_dir.glob("exlr8-dense-*.safetensors")) if dense_dir.is_dir() else []
    expert_files = sorted(experts_dir.glob("exlr8-layer-*.safetensors")) if experts_dir.is_dir() else []
    if not vocab.is_file() or not dense_files or not expert_files:
        raise UsageError(f"{snapshot} is missing exlr8 dense or expert safetensors shards")
    required = {vocab, *dense_files}
    for container in manifests:
        layers = container.get("layers")
        if not isinstance(layers, dict) or not layers:
            raise UsageError(f"{snapshot} has an invalid exlr8 layers manifest")
        for key, entry in layers.items():
            if not isinstance(key, str) or not key.isdigit() or not isinstance(entry, dict):
                raise UsageError(f"{snapshot} has an invalid exlr8 layer manifest entry: {key!r}")
            idx = int(key)
            required.add(experts_dir / f"exlr8-layer-{idx:03d}.index.safetensors")
            widths = set()
            for proj in ("gate", "up", "down"):
                widths.update(_exlr8_widths(entry.get(proj)))
            shared = entry.get("shared")
            if isinstance(shared, dict):
                for proj in ("gate", "up", "down"):
                    widths.update(_exlr8_widths(shared.get(proj)))
            if not widths:
                raise UsageError(f"{snapshot} layer {idx} declares no exlr8 bit widths")
            for bits in widths:
                required.add(experts_dir / f"exlr8-layer-{idx:03d}.k{bits}.safetensors")
    if any(not path.is_file() for path in required):
        raise UsageError(f"{snapshot} is missing required exlr8 layer shards")
    files = sorted({*required, *expert_files})
    sizes = [path.stat().st_size for path in files]
    if any(size <= 0 for size in sizes):
        raise UsageError(f"{snapshot} has an empty exlr8 safetensors shard")
    return sum(sizes)


def _snapshot_cached(snapshot: Path) -> bool:
    """Report whether the index and every tensor file it names are present."""
    try:
        if _csf_container(snapshot) is not None:
            from ignition.preparation.checkpoint import inspect_indexed_checkpoint

            inspect_indexed_checkpoint(snapshot)
            return True
        exlr8 = _exlr8_container(snapshot)
        if exlr8 is not None:
            return (snapshot / "config.json").is_file() and _exlr8_stored_bytes(exlr8, snapshot) > 0
        index_path = snapshot / "model.safetensors.index.json"
        if not index_path.exists() and (snapshot / "model.safetensors").is_file():
            return (snapshot / "model.safetensors").stat().st_size > 0
        index = json.loads(index_path.read_text())
        return all((snapshot / shard).is_file() for shard in set(index["weight_map"].values()))
    except (OSError, ValueError, KeyError, AttributeError, TypeError, UsageError):
        return False


@dataclass(frozen=True)
class ResolvedModel:
    """A recipe, the checkpoint it serves, and that checkpoint's local directory when the user named one."""

    recipe: Recipe
    checkpoint: Checkpoint
    directory: Path | None = None

    @property
    def source(self) -> str:
        """Name the checkpoint as the user chose it: a pinned revision, repository and revision, or directory."""
        if self.directory is not None:
            return str(self.directory)
        if self.checkpoint in self.recipe.checkpoints:
            return self.checkpoint.revision[:8]
        return f"{self.checkpoint.repository}@{self.checkpoint.revision[:8]}"

    @property
    def model_id(self) -> str:
        return self.directory.name if self.directory is not None else self.checkpoint.repository

    def snapshot(self, hub_cache: Path) -> Path:
        """Return the checkpoint directory, which exists only once the revision is cached."""
        if self.directory is not None:
            return self.directory
        return snapshot_directory(hub_cache, self.checkpoint)

    def verify(self, hub_cache: Path) -> None:
        """Check index metadata; recipes validate tensor storage and geometry."""
        snapshot = self.snapshot(hub_cache)
        try:
            container = _csf_container(snapshot)
            if container is not None:
                _csf_stored_bytes(container, snapshot)
                return
            exlr8 = _exlr8_container(snapshot)
            if exlr8 is not None:
                _exlr8_stored_bytes(exlr8, snapshot)
                return
            index_path = snapshot / "model.safetensors.index.json"
            if not index_path.exists() and (snapshot / "model.safetensors").is_file():
                if (snapshot / "model.safetensors").stat().st_size <= 0:
                    raise UsageError(f"{snapshot} has an invalid safetensors file size")
                return
            index = json.loads(index_path.read_text())
        except FileNotFoundError:
            return
        except (OSError, ValueError) as error:
            raise UsageError(f"{snapshot} has an unreadable safetensors index: {error}") from error
        stored = index.get("metadata", {}).get("total_size") if isinstance(index, dict) else None
        if type(stored) is not int or stored <= 0:
            raise UsageError(f"{snapshot} has an invalid safetensors total_size: {stored!r}")

    def cached(self, hub_cache: Path) -> bool:
        """Report whether the index and every tensor file it names are present."""
        return _snapshot_cached(self.snapshot(hub_cache))


def aliases(recipes: Sequence[Recipe]) -> tuple[str, ...]:
    return tuple(checkpoint.alias for recipe in recipes for checkpoint in recipe.checkpoints)


def _unsupported(reason: str, recipes: Sequence[Recipe]) -> UsageError:
    supported = aliases(recipes)
    if not supported:
        return UsageError(f"{reason}; no model recipes are registered in this CLI")
    return UsageError(f"{reason}; supported models: {', '.join(supported)}")


def _supporting(config_path: Path, source: str, recipes: Sequence[Recipe]) -> tuple[Recipe, Checkpoint]:
    try:
        architectures = json.loads(config_path.read_text())["architectures"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _unsupported(f"{source} has no readable config.json architecture", recipes) from error
    for recipe in recipes:
        for checkpoint in recipe.checkpoints:
            if isinstance(architectures, list) and checkpoint.architecture in architectures:
                return recipe, checkpoint
    raise _unsupported(f"no recipe supports architecture {architectures!r} in {source}", recipes)


def _stored_bytes(index_path: Path, source: str) -> int:
    try:
        stored = json.loads(index_path.read_text())["metadata"]["total_size"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UsageError(f"{source} has no readable model.safetensors.index.json total_size") from error
    if type(stored) is not int or stored <= 0:
        raise UsageError(f"{source} has an invalid safetensors total_size: {stored!r}")
    return stored


def _replacement(qualified: Checkpoint, repository: str, revision: str, stored_bytes: int) -> Checkpoint:
    """Describe another checkpoint of a recipe's model, scaling placement from the qualified checkpoint."""
    scale = stored_bytes / qualified.stored_bytes
    return replace(qualified, repository=repository, revision=revision, stored_bytes=stored_bytes,
                   device_bytes=round(qualified.device_bytes * scale),
                   scale_compressed_device_bytes={encoding: round(size * scale)
                       for encoding, size in qualified.scale_compressed_device_bytes.items()},
                   mapped_host_bytes=round(qualified.mapped_host_bytes * scale),
                   expansion_bytes=round(qualified.expansion_bytes * scale))


def _hub_metadata(repository: str, revision: str | None, hub_cache: Path | None,
                  recipes: Sequence[Recipe]) -> tuple[Path, Path]:
    """Fetch a repository's config and safetensors index, which name its commit, without its tensors."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError

    try:
        return tuple(Path(hf_hub_download(repository, name, revision=revision, cache_dir=hub_cache))
                     for name in ("config.json", "model.safetensors.index.json"))
    except (RepositoryNotFoundError, RevisionNotFoundError, EntryNotFoundError) as error:
        raise _unsupported(f"{repository}{'@' + revision if revision else ''} is not a safetensors checkpoint"
                           f" on Hugging Face: {type(error).__name__}", recipes) from error
    except Exception as error:  # noqa: BLE001 - Network and authorization failures share one exit code.
        raise FetchError(f"cannot read {repository} from Hugging Face: {error}") from error


def resolve(model: str, hub_cache: Path | None = None, *, recipes: Sequence[Recipe] | None = None) -> ResolvedModel:
    """Resolve an alias, a Hugging Face repository id with an optional `@revision`, or a checkpoint directory.

    A directory or repository that no recipe declares is served by the recipe
    whose architecture its config.json names.
    """
    if recipes is None:
        recipes = current_recipes()
    directory = Path(model).expanduser()
    if directory.is_dir():
        directory = directory.resolve()
        try:
            container = _csf_container(directory)
            exlr8 = None if container is not None else _exlr8_container(directory)
        except (OSError, ValueError) as error:
            raise UsageError(f"{directory} has an unreadable checkpoint manifest: {error}") from error
        metadata = directory if container is None else directory / "metadata"
        for recipe in recipes:
            for checkpoint in recipe.checkpoints:
                # A directory that a recipe declares keeps its declared placement.
                if Path(checkpoint.repository).is_absolute() and Path(checkpoint.repository).resolve() == directory:
                    return ResolvedModel(recipe, checkpoint, directory)
        recipe, qualified = _supporting(metadata / "config.json", str(directory), recipes)
        # The directory's path identifies its measurements on this host.
        revision = hashlib.sha256(str(directory).encode()).hexdigest()[:40]
        index = directory / "model.safetensors.index.json"
        single = directory / "model.safetensors"
        stored = (_csf_stored_bytes(container, directory) if container is not None else
                  _exlr8_stored_bytes(exlr8, directory) if exlr8 is not None else
                  _stored_bytes(index, str(directory)) if index.exists() else
                  single.stat().st_size if single.is_file() else qualified.stored_bytes)
        return ResolvedModel(recipe, _replacement(qualified, str(directory), revision, stored), directory)
    repository, _, revision = model.partition("@")
    if "/" not in repository:
        for recipe in recipes:
            for checkpoint in recipe.checkpoints:
                if checkpoint.alias == model:
                    if Path(checkpoint.repository).is_absolute():
                        if not Path(checkpoint.repository).is_dir():
                            raise UsageError(f"checkpoint directory is unavailable: {checkpoint.repository}")
                        return replace(resolve(checkpoint.repository, hub_cache, recipes=recipes),
                                       recipe=recipe, checkpoint=checkpoint)
                    return ResolvedModel(recipe, checkpoint)
        suggestions = get_close_matches(model, aliases(recipes), n=1, cutoff=0.6)
        hint = f"; did you mean {suggestions[0]!r}?" if suggestions else ""
        raise _unsupported(f"unknown model {model!r}{hint}", recipes)
    for recipe in recipes:
        for checkpoint in recipe.checkpoints:
            matches = (checkpoint.repository == repository if Path(checkpoint.repository).is_absolute()
                       else checkpoint.repository.casefold() == repository.casefold())
            if matches and revision in ("", checkpoint.revision):
                return ResolvedModel(recipe, checkpoint)
    config_path, index_path = _hub_metadata(repository, revision or None, hub_cache, recipes)
    recipe, qualified = _supporting(config_path, model, recipes)
    # The hub cache stores each file under its commit hash.
    replacement = _replacement(qualified, repository, config_path.parent.name, _stored_bytes(index_path, model))
    return ResolvedModel(recipe, replacement)
