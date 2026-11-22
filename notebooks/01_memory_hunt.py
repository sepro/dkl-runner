import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from dkl_core import paths
    from dkl_core.emu import DKLEmulator

    return DKLEmulator, mo, paths


@app.cell
def _(mo):
    mo.md(
        """
        # 01 · Memory hunt (Phase 1)

        Step the emulator headless, look at the screen and the memory map variables.
        Use it next to the Phase 1 tools (`dkl-watch`, `dkl-scan`, `dkl-diff`).
        """
    )
    return


@app.cell
def _(DKLEmulator, paths):
    # One emulator for the whole session; re-run this cell to reset.
    emulator = DKLEmulator(window="null") if paths.rom_path().exists() else None
    return (emulator,)


@app.cell
def _(mo):
    frames = mo.ui.slider(1, 600, value=60, label="Frames to advance")
    button = mo.ui.run_button(label="Advance")
    mo.hstack([frames, button])
    return button, frames


@app.cell
def _(button, emulator, frames, mo):
    mo.stop(emulator is None, mo.md("**No ROM found** in `data/rom/dkl.gb`."))
    if button.value:
        emulator.tick(frames.value)
    rows = [
        {"id": var.id, "name": name, "value": emulator.read(name), "status": var.status}
        for name, var in emulator.memory_map.readable().items()
        if not name.startswith("sc")
    ]
    mo.hstack([emulator.pyboy.screen.image.resize((320, 288)), mo.ui.table(rows, selection=None)])
    return


if __name__ == "__main__":
    app.run()
