"""Forward job scripts created before the execution package reorganization."""

if __name__ == "__main__":
    import sys
    from pathlib import Path
    from meganorm.API._executors.modeling import _run_batch

    _run_batch(Path(sys.argv[1]), int(sys.argv[2]))
