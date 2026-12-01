=============
Pixi Guide
=============

Simulatr uses `pixi <https://pixi.sh/>`_ for reproducible environment
management and command/task running. The `pixi` configuration lives in
:file:`pixi.toml` at the repository root.

Prerequisites
-------------

Make sure `pixi` is installed. See the `pixi installation
<https://pixi.sh/latest/#installation>`_ documentation. Once installed,
`pixi` will create and manage the project environments based on
:file:`pixi.toml`.

Environments
============

`pixi` defines several named environments (see the ``[environments]``
table in :file:`pixi.toml`). Each environment is a combination of
:ref:`features <pixi-features>` that pull in specific dependency groups
and Python versions:

.. list-table:: Pixi environments
   :header-rows: 1

   * - Environment
     - Python version
     - Composition
   * - ``default``
     - 3.13
     - ``dev`` + ``py313`` + ``apsimx``
   * - ``dev``
     - 3.13
     - ``dev`` + ``py313`` + ``apsimx``
   * - ``prod``
     - 3.13
     - ``py313`` + ``apsimx``
   * - ``py311``
     - 3.11
     - ``dev`` + ``py311`` + ``apsimx``
   * - ``py312``
     - 3.12
     - ``dev`` + ``py312`` + ``apsimx``
   * - ``py314``
     - 3.14
     - ``dev`` + ``py314`` + ``apsimx``

The ``default`` environment is used whenever you run ``pixi`` commands
without specifying an environment.

.. _pixi-features:

Features
--------

`Features <https://pixi.sh/latest/features/>`_ are groups of
dependencies and tasks that can be combined into environments:

- **``dev``**: development tooling (``pytest``, ``flake8``, ``sphinx``
  and the documentation toolchain, ``tox``, ``git-changelog``, etc.) and
  the documentation/task commands described below.
- **``py311`` / ``py312`` / ``py313`` / ``py314``**: pin the Python
  version of an environment to test compatibility across interpreters.
- **``apsimx``**: provides the system dependencies required to build and
  run the ApsimX simulator (``dotnet``, ``gtk3``, ``git``).

Activation
----------

To use a specific environment interactively, activate it with ``pixi
shell``:

.. code-block:: console

   pixi shell -e py313

Tasks
=====

`pixi tasks` (defined under ``[feature.dev.tasks]``) are project commands
you run with ``pixi run``. They run inside the ``default`` environment.

.. list-table:: Pixi tasks
   :header-rows: 1

   * - Task
     - Command
     - Description
   * - ``test``
     - ``pytest``
     - Run the test suite
   * - ``lint``
     - ``flake8 simulatr tests``
     - Lint the codebase
   * - ``docs``
     - ``sphinx-build docs docs/_build``
     - Build the documentation
   * - ``changelog``
     - ``git-changelog``
     - Update the change log
   * - ``build-conda``
     - ``pixi publish --path recipe --target-dir build``
     - Build the conda package with ``pixi publish``
   * - ``build-docker-server``
     - ``docker build -f utils/Dockerfile.server ...``
     - Build a Docker image for launching a simulator server
   * - ``run-docker-server``
     - ``docker run ...``
     - Run a Docker container launching a simulator server

The ``build-docker-server`` and ``run-docker-server`` tasks accept a
``simulator`` argument (defaulting to ``apsimx``):

.. code-block:: console

   pixi run build-docker-server -- simulator=apsimx
   pixi run run-docker-server -- simulator=apsimx

Running tests, linting, and building docs
-----------------------------------------

.. code-block:: console

   # Run the test suite
   pixi run test

   # Lint the codebase
   pixi run lint

   # Build the documentation into docs/_build
   pixi run docs

Installing the environment
--------------------------

After cloning the repository, install the default environment with:

.. code-block:: console

   pixi install

To add a new dependency, update :file:`pixi.toml` (or
:file:`pyproject.toml`) and run ``pixi install`` to resolve and install
the new packages. The resolved environment is recorded in
:file:`pixi.lock`.