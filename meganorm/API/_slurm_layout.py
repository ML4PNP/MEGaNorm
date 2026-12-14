"""Forward log-launch commands saved by earlier extraction runs."""

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(
        str(Path(__file__).with_name("_executors") / "checkpoint.py"),
        run_name="__main__",
    )
