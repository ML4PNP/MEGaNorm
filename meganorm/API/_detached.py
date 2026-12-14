"""Forward job scripts created before the execution package reorganization."""

if __name__ == "__main__":
    import sys
    from pathlib import Path
    from meganorm.API._executors.extraction import coordinate

    coordinate(Path(sys.argv[1]))
