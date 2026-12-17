============
Development
============

Links
-----

- `conda-forge simulatr feedstock <https://github.com/conda-forge/simulatr-feedstock>`_
- `simulatr on PyPI <https://pypi.org/project/simulatr/>`_

Release
-------

#. Create a branch for development
#. Make code changes
#. Ensure tests pass
#. Check that docs render correctly (including the fastapi server docs)
#. Build docker & run docker tests (ensure container shutdown to prevent interference with future local tests)
#. Update version in recipe/recipe.yaml using symantic versioning
#. Create a pull request to merge in changes
#. Merge changes after tests pass
#. Publish a relase on Github and create a tag on release that matches the version in recipe/recipe.yaml with the "v" prefix
#. Verify that the publish-to-pypi GitHub action publishes to PyPI
#. Update the simulatr-feedstock repo to publish to the conda-forge

If you want to update a running simulator service and/or n8n tool then

#. Redeploy to beam
#. Update ``SIMULATR_REMOTE_SERVER_ADDRESS`` in test environment
#. Run remote tests in tests/test_server.py
#. Update the n8n tool
#. Stop old deployment on beam once n8n tool working


.. include:: ../TODO.md
   :parser: myst_parser.sphinx_

