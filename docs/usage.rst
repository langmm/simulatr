============
Usage Guide
============

The :mod:`simulatr.apsimx` module provides everything needed to create,
modify, and run `ApsimX`_ crop simulation models and to use them as
gymnasium reinforcement-learning environments.

.. _ApsimX: https://apsiminitiative.github.io/apsimx

.. contents::
   :local:
   :depth: 2

.. _apsimx-files:

Model input files
=================

An :class:`~simulatr.apsimx.ApsimXFile` is a container for
manipulating ``.apsimx`` model input files. Files can be generated from
a crop name, copied from a bundled example, or read from an existing
path.

The examples in this guide are also run as :ref:`doctests
<sphinx.ext.doctest>` when the Sphinx ``doctest`` builder runs. Examples
that only manipulate local files always run; examples that download data
or start an ApsimX server are skipped unless the simulator is installed.

Generating a new file from a crop name
--------------------------------------

.. testcode::

   from simulatr.apsimx import ApsimXFile

   # List the crops that can be simulated
   print(ApsimXFile.available_crops())

   # List the cultivars for a given crop
   print(ApsimXFile.available_cultivars("Wheat"))

   # Generate a new Wheat model input file
   model = ApsimXFile.from_crop_name("Wheat")
   print(model.fname)      # "Wheat-Hartog-Generated.apsimx"
   print(model.crop_name)  # "wheat"

   # Write the file to disk (the model file won't be created until write is called)
   model.write(overwrite=True)

.. testoutput::
   :options: +ELLIPSIS

   ['PlantainForage', 'Barley', ..., 'Wheat']
   ['Amarok', ..., 'AGP_FAST']
   Wheat-Hartog-Generated.apsimx
   wheat

Generating a file with interactive actions
------------------------------------------

Passing ``interactive=True`` (or providing ``actions``) generates a
model file that supports runtime interventions such as sowing,
harvesting, irrigation, and fertilization.

.. testcode::

   model = ApsimXFile.from_crop_name(
       "Wheat",
       interactive=True,
       actions=["sow", "harvest", "nitrogen", "irrigate"],
   )
   print(os.path.basename(model.fname))  # "Wheat-Hartog-Generated-Interactive.apsimx"
   print(model.is_interactive)

.. testoutput::

   Wheat-Hartog-Generated-Interactive.apsimx
   True

Copying a bundled example
-------------------------

.. testcode::

   # Locate the example model file in the ApsimX installation
   src = ApsimXFile.find_example("Wheat")

   # Copy the example and make it interactive
   model = ApsimXFile.from_example(
       src,
       interactive=True,
       actions=["sow", "harvest"],
   )
   print(model.is_interactive)

.. testoutput::

   True

Reading an existing file
------------------------

.. testcode::

   model = ApsimXFile("Wheat-Existing.apsimx")
   print(model.exists)        # True
   print(model.crop_name)     # "wheat"
   print(model.crop_variety)  # e.g. "Hartog"
   print(model.location)      # e.g. "-27.581836°N, 151.320206°E"
   print(model.field_area)    # area in hectares

.. testoutput::

   True
   wheat
   Hartog
   -27.581836°N, 151.320206°E
   1.0

Getting and setting parameters
------------------------------

Parameters are addressed by name and can be read with :meth:`get` and
written with :meth:`set`.

.. testcode::

   model = ApsimXFile.from_crop_name("Wheat")
   print(model.get("latitude"))   # e.g. -27.581836
   print(model.get("longitude"))

   model.set("latitude", -27.5)
   model.write(overwrite=True)

   # Values that do not exist are an error unless a default is given
   print(model.get("nonexistent", default="not set"))

.. testoutput::

   -27.581836
   151.320206
   not set

Moving files
------------

.. testcode::

   # (Re)create a file so there is something to move
   model = ApsimXFile.from_crop_name("Wheat")
   model.write(overwrite=True)

   # Rename/move the file (returns the new path)
   new_fname = model.move(dst="wheat-copy.apsimx")
   print(new_fname)

   # Or place it in a different directory with a suffix
   model.move(directory="outputs", suffix="v2")

.. testoutput::

   wheat-copy.apsimx

.. note::
   ``crop_name`` and ``crop_variety`` describe the *target* crop. Files
   generated with :meth:`~simulatr.apsimx.ApsimXFile.from_crop_name`
   produce a bare simulation skeleton, so parameters such as ``latitude``
   are not present until you set them or start from an example file.

File nodes
==========

An ``.apsimx`` file is a tree of :class:`~simulatr.apsimx.ApsimXFileNode`
objects. You generally do not need to work with nodes directly, but they
are available for low-level manipulation.

.. testcode::

   from simulatr.apsimx import ApsimXFileNode

   # Build a node from a data resource bundled with ApsimX
   clock = ApsimXFileNode.from_data("Clock")
   print(clock.absolute_path)   # e.g. "[Clock]"

   # Build a node from a model type
   soil = ApsimXFileNode.from_param(
       "Models.Soils.Arbitrator.SoilArbitrator, Models")
   print(soil["Name"])

   # Load a node directly from a JSON file (using the bundled Clock
   # resource as an example)
   node = ApsimXFileNode.from_file("simulatr/apsimx_data/Clock.json")
   print(node["Name"])

   # Navigate the tree
   for child in soil.children:
       print(child.absolute_path)

.. testoutput::

   [Clock]
   SoilArbitrator
   Clock

Weather files
=============

:class:`~simulatr.apsimx.ApsimXWeatherFile` reads and writes ApsimX
weather files (``.met``) and can download NASA POWER data for any
location.

.. doctest::
   :skipif: not sim_installed

   >>> import datetime
   >>> from simulatr.apsimx import ApsimXWeatherFile
   >>> weather = ApsimXWeatherFile.from_location(
   ...     latitude=-27.58,
   ...     longitude=151.32,
   ...     start_date=datetime.date(1981, 7, 1),
   ...     end_date=datetime.date(1981, 12, 31),
   ... )
   >>> print(os.path.basename(weather.fname))
   apsimx_met_n27p58_151p32_1981-07-01_to_2026-05-08_from_nasa_power_weather_data.met
   >>> print(weather.start_date)  # datetime.date(1981, 7, 1)
   1981-07-01
   >>> print(weather.latitude, weather.longitude)
   -27.58 deg 151.32 deg

.. note::
   ``from_location`` caches downloaded data on disk and reuses it if a
   cached file already covers the requested dates. The earliest supported
   NASA POWER start date is ``1981-07-01``.

Soil files
==========

:class:`~simulatr.apsimx.ApsimXSoilFile` reads and writes ApsimX soil
files (``.soil.json``, e.g. ``simulatr/apsimx_data/Soil.json``) and can
generate a synthetic soil profile for any location from remote soil
data.

.. testcode::

   from simulatr.apsimx import ApsimXSoilFile

   # Load the example soil file bundled with simulatr
   example = ApsimXSoilFile("simulatr/apsimx_data/Soil.json")
   print(len(example.depths))
   print(example.depths[0])

.. testoutput::

   7
   (Quantity(0., 'mm'), Quantity(150., 'mm'))

Generating a soil profile for a location fetches a remote data source, so
it only runs when the ApsimX installation is present and the soil data
service is configured:

.. doctest::
   :skipif: not soilmat_available

   >>> from simulatr.apsimx import ApsimXSoilFile
   >>> soil = ApsimXSoilFile.from_location(latitude=-27.58, longitude=151.32)
   >>> print(soil.latitude, soil.longitude)
   -28.0 151.0
   >>> print(len(soil.depths))
   6
   >>> print(soil.depths[0])
   (Quantity(0., 'mm'), Quantity(50., 'mm'))

.. note::
   ``from_location`` downloads soil data from the configured remote
   source, converts it to the ApsimX soil format, and caches the result
   on disk so it is only generated once per location. By default
   ``ApsimXSoilFile`` uses the SoilMat data service if the
   ``SOILMAT_URL`` environment variable is set prior to calling
   simulatr. If ``SOILMAT_URL`` is not set, ``ApsimXSoilFile``
   will default to fetching data from ISRIC SoilGrids.

.. _apsimx-engine:

Running a simulation
====================

An :class:`~simulatr.apsimx.ApsimXEngine` manages communication with an
ApsimX ZMQ server running in a separate process. A working ApsimX
installation is required (see the README for install instructions), so
the engine examples below are skipped when ApsimX is not installed.

.. doctest::
   :skipif: not sim_installed

   >>> from simulatr.apsimx import ApsimXEngine
   >>> # The engine can be configured from a crop name...
   >>> engine = ApsimXEngine(crop_name="Wheat")
   >>> print(engine.crop_name)
   Wheat
   >>> # ...or from an existing model file (the bundled example here)
   >>> file_engine = ApsimXEngine(model_file="models/apsimx/Examples/Wheat.apsimx")
   >>> print(file_engine.crop_name)
   wheat

Starting and running
--------------------

.. doctest::
   :skipif: not sim_installed

   >>> import datetime
   >>> import pprint
   >>> from simulatr.apsimx import ApsimXEngine
   >>> engine = ApsimXEngine(crop_name="Wheat")
   >>> engine.start()
   >>> # Run to a specific date
   >>> engine.fast_forward(datetime.datetime(1981, 7, 10))
   >>> # Sow the crop at the current date
   >>> engine.act("sow", crop_name="Wheat", crop_variety="Hartog")
   >>> # Run forward by a timedelta and read state variables
   >>> engine.fast_forward(datetime.timedelta(days=30))
   >>> pprint.pprint(engine.getvars([
   ...     "[Clock].Today",
   ...     "[CROP].Phenology.CurrentStageName",
   ...     "[CROP].Total.Wt",
   ...     "[Weather].Rain",
   ...     "[Soil].Water.PAW",
   ... ]))
   {'[CROP].Phenology.CurrentStageName': '',
    '[CROP].Total.Wt': 0.7377332824181488,
    '[Clock].Today': datetime.datetime(1981, 8, 9, 0, 0),
    '[Soil].Water.PAW': [0.16654043641754673,
                         0.22651824862020706,
                         0.20804687399520522,
                         0.2005936883798181,
                         0.192364550537234,
                         0.1783694467175047,
                         0.1740226909365601],
    '[Weather].Rain': 0.10000000149011612}
   >>> # Apply an intervention, then run the rest of the season
   >>> engine.act("nitrogen", amount=2.0)   # kg/ha of N fertilizer
   >>> engine.act("irrigate", amount=5.0)   # mm of water
   >>> engine.fast_forward()
   >>> engine.act("harvest", crop_name="Wheat")
   >>> # Shut down the ApsimX server and clean up output files
   >>> engine.stop(cleanup=True)

.. note::
   Actions are applied at the *current* simulation date, so call
   :meth:`~simulatr.apsimx.ApsimXEngine.fast_forward` before acting to
   schedule interventions. Available actions and their parameters are
   listed in :attr:`~simulatr.apsimx.ApsimXEngine.AVAILABLE_ACTION_MAP`.

Other engine methods
--------------------

.. doctest::
   :skipif: not sim_installed

   >>> import pprint
   >>> from simulatr.apsimx import ApsimXEngine
   >>> engine = ApsimXEngine(crop_name="Wheat")
   >>> engine.start()
   >>> print(engine.current_time)   # e.g. the start of the simulation
   1980-11-05 00:00:00
   >>> print(engine.is_running)     # True while the simulation is running
   True
   >>> print(engine.status)
   paused
   >>> print(engine.current_time < engine.end_time)
   True
   >>> state = engine.resume(wait=True)  # resume a paused simulation
   >>> pprint.pprint(state)              # state before resume was called
   {'[CROP].AboveGround.N': 0,
    '[CROP].AboveGround.Wt': 0,
    '[CROP].Grain.Number': 0,
    '[CROP].Grain.Protein': 0,
    '[CROP].Grain.Size': 0,
    '[CROP].Grain.Total.N': 0,
    '[CROP].Grain.Total.Wt': 0,
    '[CROP].LAI': 0,
    '[CROP].Phenology.CurrentStageName': '',
    '[CROP].Phenology.Zadok.Stage': 0,
    '[CROP].Total.Wt': 0,
    '[Clock].Today': datetime.datetime(1980, 11, 5, 0, 0)}
   >>> engine.stop(cleanup=True)

.. _apsimx-env:

Reinforcement learning environment
==================================

:class:`~simulatr.apsimx.ApsimXEnv` wraps an
:class:`~simulatr.apsimx.ApsimXEngine` as a gymnasium
environment. The observation is the set of ``output_vars`` (default:
crop yield plus a selection of crop, soil, and weather state
variables), and the action space is built from the configured
``actions`` (default: ``["nitrogen", "irrigate"]``). These examples start
an ApsimX server process and are skipped unless ApsimX is installed.

Constructing an environment
---------------------------

.. doctest::
   :skipif: not sim_installed

   >>> from simulatr.apsimx import ApsimXEnv
   >>> env = ApsimXEnv(crop_name="Wheat")
   >>> print(type(env.observation_space).__name__)  # gymnasium space
   Box
   >>> print(type(env.action_space).__name__)       # gymnasium space
   Discrete
   >>> print(list(env.actions.keys()))              # available action names
   ['', 'nitrogen', 'irrigate']
   >>> obs, info = env.reset(seed=42)
   >>> print(obs.shape)
   (13,)
   >>> action = env.action_space.sample()
   >>> obs, reward, terminated, truncated, info = env.step(action)
   >>> env.close()

Interacting manually
--------------------

For human-in-the-loop or agent-verification workflows, the environment
can be made interactive and stepped from the terminal:

.. doctest::
   :skipif: not sim_installed

   >>> from simulatr.apsimx import ApsimXEnv
   >>> env = ApsimXEnv.create_interactive_for_human(crop_name="Wheat")
   >>> obs, info = env.reset()
   >>> print(obs.shape)
   (13,)
   >>> # The "(0, 0)" action does nothing (lets the simulation advance
   >>> # without an intervention); a user or agent would supply other
   >>> # action ids.
   >>> obs, reward, terminated, truncated, info = env.step((0, 0))
   >>> print(reward)
   0.0
   >>> env.close()

Options
-------

.. doctest::
   :skipif: not sim_installed

   >>> from simulatr.apsimx import ApsimXEnv
   >>> # Larger intervention interval (days between automatic actions)
   >>> env = ApsimXEnv(crop_name="Wheat", intervention_interval=14)
   >>> print(env.intervention_interval)
   14 days, 0:00:00
   >>> # Custom reward variable
   >>> env = ApsimXEnv(
   ...     crop_name="Wheat",
   ...     revenue_var={"name": "[CROP].Grain.Total.Wt", "cost": 0.5},
   ... )
   >>> print(env.output_vars[0])
   [CROP].Grain.Total.Wt
   >>> # Control the discretization of continuous actions
   >>> env = ApsimXEnv(crop_name="Wheat", num_levels=0, exclusive=False)
   >>> print(type(env.action_space).__name__)
   Dict
   >>> env.close()

.. _apsimx-llm:

LLM prompt generation
=====================

:class:`~simulatr.apsimx.ApsimXLLMPromptGenerator` turns an
environment's observations and action space into text prompts that can
be used with a large language model, and parses the model's responses
back into actions. This example also starts an ApsimX server, so it is
skipped unless ApsimX is installed.

.. doctest::
   :skipif: not sim_installed

   >>> from simulatr.apsimx import ApsimXEnv, ApsimXLLMPromptGenerator
   >>> env = ApsimXEnv(crop_name="Wheat")
   >>> generator = ApsimXLLMPromptGenerator.from_env(env)
   >>> # System prompt describing the environment and action space
   >>> print(generator.get_system_prompt().startswith(
   ...     "You are an agricultural management expert"))
   True
   >>> obs, info = env.reset(seed=42)
   >>> print(generator.get_turn_prompt(obs).startswith(
   ...     "We are growing Hartog Wheat"))
   True
   >>> # Parse an LLM response back into an action, then describe it
   >>> llm_response = "<answer>Apply 2.0 kg/ha of nitrogen.</answer>"
   >>> action = generator.parse_action_response(llm_response)
   >>> print(action)
   1
   >>> print(generator.describe_action(action))  #doctest: +ELLIPSIS
   <answer>Apply 2.0 kg/ha nitrogen fertilizer in the form of ...</answer>
   >>> env.close()
