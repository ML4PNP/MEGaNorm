from setuptools import setup, find_packages
from pathlib import Path
import re
import tomllib
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
with (ROOT / "pyproject.toml").open("rb") as f:
    metadata = tomllib.load(f)["tool"]["meganorm"]

# Load version from meganorm/_version.py
version = {}
with open("meganorm/_version.py") as f:
    exec(f.read(), version)


# Load dependencies from requirements.txt
def load_requirements(filename="requirements.txt"):
    with open(filename, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def pypi_readme():
    """Resolve repository-relative README links for the published description."""
    repository = metadata["repository"].rstrip("/")
    release_version = metadata["release"].get("version")
    revision = f"v{release_version}" if release_version else "main"

    def resolve(match, *, image=False):
        target = match["target"]
        if urlsplit(target).scheme or target.startswith(("#", "/")):
            return match[0]
        kind = "raw" if image else "tree" if target.endswith("/") else "blob"
        url = f"{repository}/{kind}/{revision}/{target}"
        return f"{match['prefix']}{url}{match['suffix']}"

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text = re.sub(
        r"(?P<prefix>!?\[[^\]\n]*\]\()(?P<target>[^\s)]+)(?P<suffix>\))",
        lambda match: resolve(match, image=match["prefix"].startswith("!")),
        text,
    )
    return re.sub(
        r"""(?P<prefix>\bsrc=["'])(?P<target>[^"']+)(?P<suffix>["'])""",
        lambda match: resolve(match, image=True),
        text,
    )


setup(
    name="meganorm",
    version=version["__version__"],
    description="A Python package for normative modeling on large-scale EEG and MEG data.",
    long_description=pypi_readme(),
    long_description_content_type="text/markdown",
    author="Seyed Mostafa Kia, Mohammad Zamanzadeh, Ymke Verduyn",
    license="GNU GPLv3",
    url=metadata["repository"],
    project_urls={
        "Documentation": metadata["documentation"],
        "Source": metadata["repository"],
        "Software DOI": "https://doi.org/" + metadata["software-concept-doi"],
        "Scientific paper": "https://doi.org/" + metadata["paper-doi"],
    },
    packages=find_packages(),
    python_requires=">=3.12,<3.13",
    install_requires=load_requirements(),
    extras_require={
        "dev": [
            "black",
            "pytest",
            "pytest-cov",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    include_package_data=True,
    package_data={
        "meganorm": ["layouts/*.json"],
    },
)
