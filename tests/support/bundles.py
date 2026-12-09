"""Native synthetic inputs and portable bundle construction/tampering helpers."""

import hashlib
import json
import stat
import zipfile
import numpy as np
import pandas as pd
from pcntoolkit import HBR, NormData


def data(name="train", responses=("roi",), *, batch_effects=("site",)):
    rng = np.random.default_rng(2026 if name == "train" else 2027)
    frame = pd.DataFrame(
        {"age": np.tile(np.linspace(20, 70, 12), 2), "site": np.repeat(["A", "B"], 12)}
    )
    if "sex" in batch_effects:
        frame["sex"] = np.tile(["F", "M"], len(frame) // 2)
    for i, response in enumerate(responses):
        frame[response] = (i + 1) * (
            1 + (0.1 + 0.02 * i) * frame.age + rng.normal(0, 0.3, len(frame))
        )
    frame["participant"] = [f"PRIVATE_{name}_{i}" for i in range(len(frame))]
    return NormData.from_dataframe(
        name,
        frame,
        covariates=["age"],
        response_vars=list(responses),
        batch_effects=list(batch_effects),
        subject_ids="participant",
    )


def hbr():
    return HBR(draws=20, tune=20, chains=2, cores=1, progressbar=False)


def recipe_for(metadata):
    from meganorm.API import Config, Dataset
    from meganorm.API._provenance import capture_provenance
    import pandas as pd

    return capture_provenance(
        Config(),
        [
            Dataset(
                name="fixture",
                root="/synthetic",
                task="rest",
                extension=".fif",
                device="MEGIN",
            )
        ],
        pd.DataFrame(),
        tuple(r["name"] for r in metadata["responses"]),
    ).recipe


def export_model(model, *, metadata, output_dir, metadata_reviewed=False, **kwargs):
    # Native adapter fixtures use the same captured-recipe format as public fits.
    from meganorm.sharing.bundle import _export_model
    import copy

    metadata = copy.deepcopy(metadata)
    recipe = recipe_for(metadata)
    metadata["recipe_sha256"] = recipe.sha256
    return _export_model(
        model,
        metadata=metadata,
        recipe=recipe.to_dict(),
        output_dir=output_dir,
        metadata_reviewed=metadata_reviewed,
        **kwargs,
    )


def load_backend(path, **kwargs):
    from meganorm.sharing.bundle import _load_bundle

    return _load_bundle(path, **kwargs)[0]


def export(model, metadata, path):
    return export_model(
        model, metadata=metadata, output_dir=path, metadata_reviewed=True
    )


def rewrite_bundle(source, dest, mutate):
    """Rehash a tampered payload so tests exercise validation beyond hashes."""
    from meganorm.sharing import canonical_manifest

    with zipfile.ZipFile(source) as z:
        contents = {n: z.read(n) for n in z.namelist()}
    mutate(contents)
    manifest = json.loads(contents["manifest.json"])
    for entry in manifest["files"]:
        content = contents[entry["path"]]
        entry.update(
            size_bytes=len(content), sha256=hashlib.sha256(content).hexdigest()
        )
    contents["manifest.json"] = canonical_manifest(manifest)
    with zipfile.ZipFile(dest, "w") as z:
        for name in sorted(contents):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            z.writestr(info, contents[name])
