# License Apache 2.0: (c) 2026 Atena-Reply

import os
import re
from pathlib import Path
from urllib.parse import urlparse

import synalinks

from openarena.datasets.dataset import Dataset


class HuggingFaceDataset(Dataset, synalinks.datasets.HuggingFaceDataset):
    """A HuggingFace `datasets` source: a public benchmark, or a team dataset on the Hub.

    The library's own loader, behind the engine's door: the rows are what
    `datasets.load_dataset` yields, every split in order when no `split`
    is named, and a hand-written schema is closed before it is read. Any
    other key goes to `load_dataset` (`data_files`, `token`, ...).

    Args:
        path (str): The dataset repo or builder name.
        name (str): Optional. The configuration (subset).
        split (str): Optional. The split; every split in order when None.
        revision (str): Optional. A commit, branch or tag to pin the rows to.
        streaming (bool): Download the rows on demand (the default); False
            downloads the dataset, which is also when its length is known
            without a `limit`.
        input_data_model (DataModel): See `Dataset`.
        input_schema (dict | str): See `Dataset`.
        input_template (str): See `Dataset`.
        output_data_model (DataModel): See `Dataset`.
        output_schema (dict | str): See `Dataset`.
        output_template (str): See `Dataset`.
        tools_template (str): See `Dataset`.
        batch_size (int): Examples per yielded batch. Defaults to 1.
        limit (int): Optional. See `Dataset`.
        repeat (int): See `Dataset`.
        **kwargs: Forwarded to `datasets.load_dataset`.
    """

    def __init__(
        self,
        path,
        *,
        name=None,
        split=None,
        revision=None,
        streaming=True,
        input_data_model=None,
        input_schema=None,
        input_template=None,
        output_data_model=None,
        output_schema=None,
        output_template=None,
        tools_template=None,
        batch_size=1,
        limit: int = None,
        repeat: int = 1,
        **kwargs,
    ):
        super().__init__(
            input_data_model=input_data_model,
            input_schema=input_schema,
            input_template=input_template,
            output_data_model=output_data_model,
            output_schema=output_schema,
            output_template=output_template,
            tools_template=tools_template,
            batch_size=batch_size,
            limit=limit,
            repeat=repeat,
            path=path,
            name=name,
            split=split,
            revision=revision,
            streaming=streaming,
            **kwargs,
        )
        self.commit = _commit(self._dataset) if _in_repository(kwargs.get("data_files")) else None
        # Images and audio come as their files' bytes, which `as_image` and `as_audio` hand on: decoding them would
        # need Pillow or torchcodec, and the model wants the file anyway.
        self._dataset = undecoded(self._dataset)


def _in_repository(data_files) -> bool:
    """Whether an entry's `data_files` (one, a list, or either per split) are all the repository's own: `load_dataset` reads
    a relative path at the commit, and an absolute path or a URL where it is, whatever the commit."""
    if isinstance(data_files, dict):
        data_files = list(data_files.values())
    if isinstance(data_files, (list, tuple)):
        return all(map(_in_repository, data_files))
    return data_files is None or not (os.path.isabs(data_files) or urlparse(data_files).scheme)


def _commit(dataset) -> str | None:
    """The commit of the Hub's repository that `load_dataset` read `dataset` at, whatever the entry's `revision` is; None when it does not say.

    `load_dataset` asks the Hub which commit a branch, a tag or nothing stands for, and reads every file at that one: its
    builder's `hash`, which names the folder downloaded rows are kept in. Read there, not asked again: the answer could
    have changed, and offline `load_dataset` takes the copy on disk whatever the `revision`.
    """
    if hasattr(dataset, "keys"):
        dataset = next(iter(dataset.values()), None)
    if files := getattr(dataset, "cache_files", None):
        found = Path(files[0]["filename"]).parent.name
    else:
        source = getattr(dataset, "_ex_iterable", None)  # private: streamed rows say it nowhere else
        source = next(iter(getattr(source, "ex_iterables", None) or [source]))  # `train+test`: the first split
        read = getattr(source, "generate_tables_fn", None) or getattr(source, "generate_examples_fn", None)
        found = getattr(getattr(read, "__self__", None), "hash", None)
    # Another loader (`json`, a local folder) has a hash of its own there, of another length.
    return found if isinstance(found, str) and re.fullmatch("[0-9a-f]{40}", found) else None


def undecoded(dataset):
    """`dataset` with its image and audio columns, nested ones too, left undecoded: `{bytes, path}`, the file as stored."""
    if hasattr(dataset, "keys"):
        return type(dataset)({name: undecoded(split) for name, split in dataset.items()})
    features = getattr(dataset, "features", None)
    if features is None:
        return dataset
    undecoded_features = _undecoded_feature(features)
    return dataset if undecoded_features == features else dataset.cast(undecoded_features)


def _undecoded_feature(feature):
    """`feature` with every `Image` and `Audio` in it, however deep in a dict, list or sequence, set not to decode."""
    from datasets import Audio, Image

    if isinstance(feature, (Image, Audio)):
        return type(feature)(decode=False) if feature.decode else feature
    if isinstance(feature, dict):
        return type(feature)({name: _undecoded_feature(sub) for name, sub in feature.items()})
    if isinstance(feature, list):
        return [_undecoded_feature(sub) for sub in feature]
    if hasattr(feature, "feature"):
        inner = _undecoded_feature(feature.feature)
        return feature if inner == feature.feature else type(feature)(inner, **{k: v for k, v in vars(feature).items() if k not in ("feature", "id", "_type")})
    return feature
