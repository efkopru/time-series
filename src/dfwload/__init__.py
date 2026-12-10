"""dfwload: data pipeline and backtesting harness for a DFW electricity demand practice project.

The modules of the pipeline. Its three steps are the commands of cli.py, and DETAILS.md
is the guide to all of it:

    config        the paths, addresses and settings that the other modules import
    download      fetches the sources into data/raw         uv run dfwload download
    ercot, weather, population, eia
                  each reads the raw files of one source
    build         turns data/raw into data/processed        uv run dfwload build
    compare       works the comparison behind the quality   uv run dfwload compare
                  code sources_disagree out again

The harness is imported from a notebook or a script, has no command and reads no file:
backtest (the folds and the replay), metrics (the error measures) and baselines (the
seasonal naive forecast). The package holds no other forecast.
"""

# The same number as `version` in pyproject.toml, which is the version the installed
# package reports. Each is written by hand, and nothing in the package reads this one.
__version__ = "0.1.0"
