# Change Log
All notable changes to this project will be documented in this file.
This project adheres to [Semantic Versioning](http://semver.org/).

<!-- git-cliff: end of header -->

## 0.2.1 - 2026-12-18

### Bug Fixes

- Wrapper to import DSSATTools that cleans up temporary symlinks created by the package

### Miscellaneous Tasks

- Pull in changes to utils/update_version.py from yggdrasil-rapidjson
- Fetch tags on GHA workflow to publish docs so that the version is correct
- Split pixi dev feature into test, docs, & dev and remove redundant dev environment (use default instead)
- Added dev tools from yggdrasil-rapidjson
- *(release)* Prepare for 0.2.1


## 0.2.0 - 2026-12-17

### Features

- Add CLI options to allow running a panel of crops/varieties
- Create apsimx crop categories
- Added methods for plotting results
- Add soil data files for ApsimX, DSSAT, SMAP L4, ISRIC SoilGrids, SoilMat, SSURGO, and HUMERIS (currently disabled)
- Add method for checking if a data file covers the required location/time and use it in crop initialization
- Add argument for allowing engines to be run non-interactively
- Added SimulatorFieldInfo for attaching simulator metadata to simulation parameters and use it instead of EXPLICIT_PARAM and PARAM_NODES
- Update ApsimX simulator to use the most recent commit which updates to dotnet 10.0 and moves from msgpack to json serialization
- Add create_from_parameters method to generalize input file creation from parameters and use it to pass on model parameters like weed_name
- Add option to include a weed crop in ApsimX simulation and weed action for removing weeds
- Added ParameterCalculator, ParameterValidator & ParameterNormalizer for registering methods that can be used to derive, validate, and normalize data file parameters
- Added dont_fetch_weather and dont_fetch_soil to crop simulator parameters to allow disabling use of external data
- Update how sow/harvest is scheduled and allow for sowing at simulation start or harvesting at simulation end
- Add support for units via yggdrasil-python-rapidjson
- Added USDA text class calculator
- Added class for storing records for times and use it in the engine base class for the history and providing an actions schedule

### Bug Fixes

- Seed reduction via weed action was not setting the correct population parameter
- Skip fields hidden from server when processing fields for n8n form
- Don't calculate parameters for normalization in get_universal_parameter_map. instead normalize calculated parameters after calculation. (may need to re-run normalization for parameters not calculated).
- Sort crop names and cultivars found by searching apsimx files to ensure reproducibility between operating systems

### Dependencies

- scipy (for interpolation/extrapolation)
- yggdrasil-python-rapidjson (for units)

### Documentation

- Updated content, theme and to use numpy docstrings
- Added missing docstrings

### Testing

- Disable tests involving downloaded data unless --run-download passed to pytest
- Add tests for data file construction from compatibles files and downloads
- Added test of create_interactive_for_human
- Added doc tests
- Add test for weeds

### Miscellaneous Tasks

- Add BaseFile in utils and restructure so that BaseModelFile is not used in data
- Refactor CLI to use classes and class registry for modularity
- Updated summary GHA jobs to check for cancellation
- Added hooks for commit validation and pixi tasks for setting up hooks and generating changelog using git-cliff
- Added script from yggdrasil_rapidjson for updating the version
- Make git clone based install generic for use by other models
- Make data class parameter access more generic for interoperability
- Added generic methods for getting/setting parameters and converting parameter names between universal names and internal aliases
- Add options to serve cli to disable downloads and/or set the data directory and use that when launching a local server for testing
- Add user prompts before costly download calls
- Set the minimum supported version of Python to 3.11
- Refactor data files to use independent/dependent parameters lists so that resampling can be generic (e.g. soil layers, location, time)
- Disable HUMERIS class to prevent accidentally loading data into memory until a better solution can be found


## [v0.1.0](https://github.com/langmm/simulatr/releases/tag/v0.1.0) - 2026-08-20

<small>[Compare with v0.0.1](https://github.com/langmm/simulatr/compare/v0.0.1...v0.1.0)</small>

### Features

- Tools for hosting simulator engines as fastapi applications on beam
- Tools for creating n8n tools for simulator engine applications
- CLI for managine simulator applications and n8n tools
- Support for soil file input to crop models
- Utilities for iterating over pydantic fields that checks for annotations that should be skipped (used for n8n forms and CLI)
- Ability to create ApsimX models piecewise from components

### Added

- Added flag to prevent hang on apsimx termination due to failed connection ([27da4bf](https://github.com/langmm/simulatr/commit/27da4bfea8163c0aa478c7940ca5dd9c4c236a8b) by Meagan Lang).
- Added option to force reinstallation of simulator ([0f6846c](https://github.com/langmm/simulatr/commit/0f6846cfed36623406c88e51b119e5907b5b3420) by Meagan Lang).
- Added dockerfile and pixi tasks for building/running docker image containing server ([4128bbf](https://github.com/langmm/simulatr/commit/4128bbf9370a8da22075687789d31410e808a60f) by Meagan Lang).
- Added output_vars & timestep fields to model engine for use with server and update how the resume methods works to allow for a variable timestep ([0cb714e](https://github.com/langmm/simulatr/commit/0cb714eba254c59b06e96d70dc499bacee571666) by Meagan Lang).
- Added soil file base class and ISRIC class for getting data from ISRIC SoilGrids (the REST API is not stable atm so this should not be the default soil data source) Begin matching data model to server Move data classes into data module and add a BaseDataFile class for more uniform treatment of conversion between data files and caching ([bbac3d7](https://github.com/langmm/simulatr/commit/bbac3d7817aae11f09a3d6310b9df1f6d7963c8c) by Meagan Lang).
- Added apsimx conda dependencies to recipe ([caa6fa2](https://github.com/langmm/simulatr/commit/caa6fa23c7b50596556b732206b0ff288f3043bf) by Meagan Lang).
- Added summary job to conda build GHA workflow for use in rulesets Set python_min in recipe context to allow building outside conda-forge Lint ([a5509c1](https://github.com/langmm/simulatr/commit/a5509c149440a2dc9fa53c0aaf685ab60a58ff01) by Meagan Lang).
- Added docs on release process and added badges to README.md ([0ce6982](https://github.com/langmm/simulatr/commit/0ce69826c7705a7b532a2bc012f800df822e100c) by Meagan Lang).
- Added CHANGELOG ([79a894d](https://github.com/langmm/simulatr/commit/79a894d9eb5e6726e0b4292afa0de02b58385541) by Meagan Lang).

## [v0.0.1](https://github.com/langmm/simulatr/releases/tag/v0.0.1) - 2026-08-07

<small>[Compare with first commit](https://github.com/langmm/simulatr/compare/324cfff51d20d4a57f146604e5bbe60959c564f5...v0.0.1)</small>

Initial release migrating from [ApsimXGym](https://github.com/langmm/ApsimX/tree/yggdrasil/ApsimXGym).

### Features included

- Support for ApsimX simulator engine including installation from GitHub
- Classes for running simulator engines interactively
- Classes for running simulator engines as [gymnasium](https://gymnasium.farama.org/) RL environments
- Ability to generated LLM prompts for simulator based RL environments for [AgriManager](https://github.com/CHIGUI0/AgriManager)
- CLI for running simulators and managing simulatr configuration
- pixi environments and tasks
- Sphinx based [documentation](https://langmm.github.io/simulatr) with GHA workflow to automatically updated
- Conda recipe with GHA workflow to build recipe
- Tests for all classes with GHA workflow to run tests
