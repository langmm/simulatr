# Simulatr

[![PyPI version](https://img.shields.io/pypi/v/simulatr.svg)](https://pypi.org/project/simulatr/)
[![Python versions](https://img.shields.io/pypi/pyversions/simulatr.svg)](https://pypi.org/project/simulatr/)
[![PyPI downloads](https://img.shields.io/pypi/dm/simulatr.svg)](https://pypi.org/project/simulatr/)
[![License](https://img.shields.io/pypi/l/simulatr.svg)](https://github.com/langmm/simulatr/blob/main/LICENSE.txt)
[![Tests](https://github.com/langmm/simulatr/actions/workflows/runtests.yml/badge.svg)](https://github.com/langmm/simulatr/actions/workflows/runtests.yml)
[![Conda build](https://github.com/langmm/simulatr/actions/workflows/build-conda.yml/badge.svg)](https://github.com/langmm/simulatr/actions/workflows/build-conda.yml)
[![Docs](https://github.com/langmm/simulatr/actions/workflows/publish-docs.yml/badge.svg)](https://langmm.github.io/simulatr/)

<!--intro-start-->

Simulatr provides tools for interacting with simulators including [gymnasium](https://gymnasium.farama.org/) environments for reinforcement learning, FastAPI server wrapping for use of simulators as tools for agentic AI, and tools for running simulators interactively.

# Installation

Simulatr can be installed via pip (from PyPI or source), conda/mamba, or `pixi` can be used to manage the environment from the source code.

## With pip

If you use pip to install simulatr (either from PyPI or from source), you will also need to install any non-python simulator dependencies as outlined below prior to running the simulatr installation CLI or allowing simulatr to install the dependencies at runtime.

From PyPI...

```
pip install simulatr
```

From source..

```
pip install -e .
```

## With conda/mamba

```
conda install -c conda-forge simulatr
```

## With pixi

If you have [pixi](https://pixi.sh/) installed, you can install the pinned environment and all of its dependencies from source with:

```
pixi install
```

Any of the commands below can be run in the pixi environment by prefixing the command with `pixi run` (e.g. `pixi run python -m simulatr install`)

# Simulator installation

Simulatr will attempt to install the required simulators automatically, but you can also install the simulators yourself via the simulatr CLI before running a simulator. 

```
python -m simulatr install
```

## With pixi

```
pixi run python -m simulatr install
```

# Simulators

The following simulators are currently supported, additional information about them can be found [here](https://langmm.github.io/simulatr/simulators)

| Simulator                                                            | Non-Python dependencies |
|----------------------------------------------------------------------|-------------------------|
| [ApsimX](https://docs.apsim.info/)                                   | .NET SDK, GTK3, GtkSourceView |


# Running a simulator

## Running to completion

```
python -m simulatr run apsimx --crop-name wheat --from-example
```

## Running interactively

```
python -m simulatr run apsimx --crop-name wheat --from-example --timestep=10  # days
```

<!--intro-end-->
