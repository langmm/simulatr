import os
import glob
import importlib
import tempfile
import numpy as np
from typing import (
    Optional, Any, List, ClassVar,
    Mapping
)
from simulatr import logger
from simulatr.utils import readonly_cached_property
from simulatr.data import (
    BaseWeatherFile, BaseSoilFile,
    NASAPOWERWeatherFile,
    SoilMatFile,
    ISRICSoilGridsFile,
)


def _clean_dssat_thread():
    r"""Remove dangling symlinks in the temporary DSSAT directories.

    :mod:`DSSATTools.run` creates a directory of symlinks to its data
    files under the system temp directory (e.g. ``<tmp>/DSSAT048``) at
    import time. It removes existing links with ``os.path.exists``,
    which returns ``False`` for dangling symlinks (those pointing at a
    path that no longer exists, e.g. after the Python site-packages
    directory changes). The stale link then blocks the recreation with
    :func:`os.symlink`, raising ``FileExistsError``.

    This function removes any such dangling symlinks from the ``DSSAT*``
    directories under the system temp directory so that DSSATTools can
    recreate them on its next import.

    Returns:
        list: Paths of dangling symlinks that were removed.
    """
    out = []
    tmp = tempfile.gettempdir()
    for entry in glob.glob(os.path.join(tmp, "DSSAT*")):
        if not os.path.isdir(entry) or os.path.islink(entry):
            continue
        for name in sorted(os.listdir(entry)):
            link = os.path.join(entry, name)
            if os.path.islink(link) and not os.path.exists(link):
                os.remove(link)
                out.append(link)
        logger.debug(f"Cleaned stale DSSAT symlinks in {entry}")
    return out


_dssattools_cleaned = False


def _import_dssattools(module_name: str):
    r"""Import a DSSATTools submodule, cleaning stale temp state first.

    Args:
        module_name: Name of the DSSATTools submodule to import
            (e.g. ``"DSSATTools.weather"``).

    Returns:
        object: The imported submodule.
    """
    global _dssattools_cleaned
    if not _dssattools_cleaned:
        _clean_dssat_thread()
        _dssattools_cleaned = True
    return importlib.import_module(module_name)


# DSSATTools is imported directly by other modules too (e.g. the
# ``tools_installed`` check in ``simulatr.data``), so clean the stale
# DSSAT temp state as soon as this module is imported, before any of
# those direct imports can run. Importing ``simulatr`` always imports
# ``simulatr.dssat`` via ``simulatr/__init__``.
_clean_dssat_thread()


class DSSATFileMixin:

    _aliases: ClassVar[Mapping[str, str]] = {}
    _skipped: ClassVar[List[str]] = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @classmethod
    def get_DSSATTools_type(cls) -> type:
        r"""Get the tool class."""
        raise NotImplementedError

    @classmethod
    def empty_contents(cls):
        r"""Create empty contents for a file wrapper instance."""
        import pandas as pd
        return {
            "constants": {},
            "columns": pd.DataFrame(),
        }

    @readonly_cached_property
    def _internal_parameters(self) -> list:
        r"""list: Set of weather parameters contained by this file."""
        out = []
        for k, v in self.contents["constants"].items():
            if v is None:
                continue
            out.append(k)
        for k in self.contents["columns"].columns:
            try:
                if np.isnan(self.contents["columns"][k]).all():
                    continue
            except TypeError:
                pass
            out.append(k)
        return out

    @readonly_cached_property
    def tool(self):
        return self.contents2tool(self.contents)

    @classmethod
    def contents2tool(cls, contents):
        kwargs = {k: v for k, v in contents["constants"].items()}
        kwargs["table"] = contents["columns"]
        for k in cls.SCALAR_PARAMETERS:
            if k not in kwargs:
                kwargs[k] = None
        for k, v in cls._aliases.items():
            if v in kwargs:
                kwargs[k] = kwargs.pop(v)
        return cls.get_DSSATTools_type()(**kwargs)

    @classmethod
    def tool2contents(cls, x):
        DescriptionType = _import_dssattools(
            "DSSATTools.base.partypes").DescriptionType
        df = x.to_dataframe()
        for k in df.columns:
            if k in cls._skipped:
                del df[k]
                continue
            try:
                if k in cls.STRING_PARAMETERS:
                    if not df[k].any():
                        del df[k]
                elif np.isnan(df[k]).all():
                    del df[k]
            except TypeError:
                pass
        out = {
            "constants": {},
            "columns": df,
        }
        for k, v in x.items():
            if k in cls._aliases:
                k = cls._aliases[k]
            if isinstance(v, DescriptionType):
                v = str(v)
            if k in cls._skipped:
                continue
            elif k in cls.STRING_PARAMETERS:
                if v:
                    out["constants"][k] = v
            elif not np.isnan(v):
                out["constants"][k] = v
        return out

    @classmethod
    def from_tool(cls, x):
        return cls(None, contents=cls.tool2contents(x))

    def _get(self, name: str):
        r"""Get a parameter from the file.

        Args:
            name: Parameter name.

        Returns:
            Parameter value.

        Raises:
            KeyError: If name is not a valid parameter name.

        """
        if name in self.HEADER_PARAMETERS + self.SCALAR_PARAMETERS:
            return self.contents["constants"][name]
        return np.array(self.contents["columns"][name])

    def _set(self, name: str, value: Any,
             allow_add: Optional[bool] = False) -> Any:
        r"""Set a parameter in the file.

        Args:
            name: Parameter name.
            value: Parameter value.
            allow_add: Allow for a new parameter value to be added.

        Raises:
            KeyError: If name is not a valid parameter name.

        """
        if name in self.HEADER_PARAMETERS + self.SCALAR_PARAMETERS:
            if (not allow_add) and name not in self.contents["constants"]:
                raise KeyError(name)
            self.contents["constants"][name] = value
            return
        if (not allow_add) and name not in self.contents["columns"]:
            raise KeyError(name)
        self.contents["columns"][name] = value

    def update_param(self, contents: Any) -> None:
        r"""Merge downloaded parameters into the current data.

        Args:
            contents: New data to incorporate.

        """
        # TODO: Currently untested and dataframe in columns is just
        #   replaced rather than updated
        for k in ["contents", "columns"]:
            self.contents[k].update(contents[k])


class DSSATWeatherFile(DSSATFileMixin, BaseWeatherFile):
    r"""Container for DSSAT weather data.

    DSSAT weather data is stored in ``.WTH`` files that contain a
    header line followed by daily records of solar radiation, maximum
    temperature, minimum temperature, and precipitation.

    """

    NAME: ClassVar[str] = "dssat_wth"
    DESC: ClassVar[str] = "DSSAT Weather"
    DEFAULT_EXTERNAL_TYPE: ClassVar[type] = NASAPOWERWeatherFile
    _default_ext: ClassVar[str] = ".WTH"
    REQUIRED_PARAMETERS: ClassVar[List[str]] = [
        "insi", "lat", "long", "elev", "tav", "amp",  # "refht", "wndht",
        "date", "srad", "tmin", "tmax", "rain",
    ]
    INDEPENDENT_PARAMETERS: ClassVar[List[str]] = [
        "date",
    ]
    STRING_PARAMETERS: ClassVar[List[str]] = [
        "insi",
    ]
    HEADER_PARAMETERS: ClassVar[List[str]] = []
    SCALAR_PARAMETERS: ClassVar[List[str]] = [
        "insi", "lat", "long", "elev", "tav", "amp", "refht", "wndht",
    ]
    SORTED_PARAMETERS: ClassVar[List[str]] = [
        'date', 'srad', 'tmax', 'tmin', 'rain', 'dewp', 'wind',
    ]
    PARAMETER_UNITS: ClassVar[Mapping[str, str]] = {
        "elev": "m",
        "tav": "degC",
        "amp": "degC",
        "refht": "m",
        "wndht": "m",
        "srad": "MJ/m^2/day",
        "tmin": "degC",
        "tmax": "degC",
        "rain": "mm",
        "dewp": "degC",
        "wind": "km/day",
        "PAR": "mol/m^2/day",
        # "evap": "",
        # "rhum": "",
    }
    PARAMETER_ALIASES: ClassVar[Mapping[str, str]] = {
        "lat": "latitude",
        "long": "longitude",
        "date": "time",
        "elev": "elevation",
        "tav": "temperature_avg",
        "amp": "temperature_amp",
        "srad": "radiation_surface",
        "tmin": "temperature_min",
        "tmax": "temperature_max",
        "rain": "precipitation",
        "dewp": "temperature_dew",
        "wind": "wind_speed",
    }
    PARAMETER_DEFAULTS: ClassVar[Mapping[str, any]] = {
        "insi": "WSTA",
    }
    PARAMETER_PRECISION: ClassVar[Mapping[str, int]] = {
        "lat": 3,
        "long": 3,
        "elev": 0,
        "tav": 1,
    }
    REQUIRED_OPTIONAL_PACKAGES: ClassVar[List[str]] = ["DSSATTools"]

    @staticmethod
    def _on_registration(cls):
        BaseWeatherFile._on_registration(cls)
        for k in cls.DEPENDENT_PARAMETERS:
            if k not in cls.PARAMETER_PRECISION:
                cls.PARAMETER_PRECISION[k] = 1

    @classmethod
    def get_DSSATTools_type(cls) -> type:
        r"""Get the tool class."""
        return _import_dssattools("DSSATTools.weather").WeatherStation

    @readonly_cached_property
    def _internal_parameters(self) -> list:
        r"""list: Set of weather parameters contained by this file."""
        out = []
        for k, v in self.contents["constants"].items():
            if v is None:
                continue
            out.append(k)
        for k in self.contents["columns"].columns:
            try:
                if np.isnan(self.contents["columns"][k]).all():
                    continue
            except TypeError:
                pass
            out.append(k)
        return out

    @classmethod
    def tool2contents(cls, x):
        import pandas as pd
        out = super().tool2contents(x)
        out["columns"]["date"] = pd.to_datetime(
            out["columns"]["date"]).dt.as_unit("us")
        return out

    @classmethod
    def _read(cls, fname: str):
        r"""Read a model input file.

        Args:
            fname: Path to file to read.

        Returns:
            object: File contents.

        """
        WeatherStation = _import_dssattools(
            "DSSATTools.weather").WeatherStation
        wst = WeatherStation.from_files([fname])
        return cls.tool2contents(wst)

    @classmethod
    def _write(cls, fname: str, contents):
        r"""Write a model input file.

        Args:
            fname: Path to file to write.
            contents: File contents to write.

        """
        x = cls.contents2tool(contents)
        with open(fname, 'w') as fd:
            fd.write(x._write_wth())


class DSSATSoilFile(DSSATFileMixin, BaseSoilFile):
    r"""Container for DSSAT soil data.

    DSSAT soil data is stored in ``.SOL`` profile files that contain a
    header identifying the profile followed by layer records of
    physical and chemical properties.

    """

    NAME: ClassVar[str] = "dssat_sol"
    DESC: ClassVar[str] = "DSSAT Soil"
    DEFAULT_EXTERNAL_TYPE: ClassVar[type] = SoilMatFile
    _default_ext: ClassVar[str] = ".SOL"
    INDEPENDENT_PARAMETERS: ClassVar[List[str]] = [
        "slb",
    ]
    REQUIRED_PARAMETERS: ClassVar[List[str]] = [
        "pedon",
        "soil_series_name",
        "lat", "long",
        "slu1",
    ]
    STRING_PARAMETERS: ClassVar[List[str]] = [
        "pedon",
        "soil_data_source",
        "soil_clasification",
        "soil_series_name",
        "site", "country",
        "scs_family",
        "scom", "smhb", "smpx", "smke",
        "slmh",
    ]
    SCALAR_PARAMETERS: ClassVar[List[str]] = [
        "pedon",
        "salb", "slu1", "sldr", "slro", "slnf", "slpf",
        "soil_data_source",
        "soil_clasification",
        "lat", "long",
        "soil_series_name",
        "site", "country",
        "scs_family", "scom", "smhb", "smpx", "smke",
    ]
    SORTED_PARAMETERS: ClassVar[List[str]] = [
        "slb", "slmh", "slll", "sdul", "ssat", "ssks", "sbdm", "sloc",
        "slcl", "slsi", "slcf", "slni", "slhw", "scec",
    ]
    PARAMETER_ALIASES: ClassVar[Mapping[str, str]] = {
        # TODO: Verify these mappings against the DSSAT soil file
        #   specification.
        "lat": "latitude",
        "long": "longitude",
        "soil_clasification": "texture_class",
        "slb": "bottom_depth",
        "slll": "wilting_point",  # Lower limit
        "sdul": "dul",  # Drained upper limit
        "ssat": "sat",  # Saturated
        "ssks": "ksat",
        "sbdm": "bulk_density",
        "sloc": "organic_carbon",
        "slcl": "clay",
        "slsi": "silt",
        "slcf": "rocks",
        "srgf": "root_growth_factor",
        "slhw": "pH",
        "scec": "cec",
        "slni": "nitrogen",
        "salb": "albedo",
    }
    PARAMETER_UNITS: ClassVar[Mapping[str, str]] = {
        "salb": "fraction",
        "slu1": "mm",
        "slnf": "fraction",
        "slpf": "fraction",
        "slb": "cm",
        "slll": "cm**3/cm**3",
        "sdul": "cm**3/cm**3",
        "ssat": "cm**3/cm**3",
        "ssks": "cm/hr",
        "sbdm": "g/cm3",
        "slcl": "%",
        "slsi": "%",
        "slcf": "%",
        "srgf": "fraction",
        "sloc": "%",
        "slhw": "",
        "scec": "cmol/kg",
        "slni": "%",
        "caco3": "g/kg",
    }
    PARAMETER_DEFAULTS: ClassVar[Mapping[str, Any]] = {
        "pedon": 10 * "0",
        "soil_series_name": "Generated",
        "site": "Generic",
        "country": "Generic",
        # "slu1": "USDA",
    }
    PARAMETER_PRECISION: ClassVar[Mapping[str, int]] = {
        "slb": 0,
        "slll": 3,
        "sdul": 3,
        "ssat": 3,
        "srgf": 3,
        "ssks": 2,
        "sbdm": 2,
        "sloc": 2,
        "slni": 3,
        "caco3": 2,
        "slal": 2,
        "slfe": 2,
        "slmn": 2,
        "slbs": 2,
        "slpa": 2,
        "slpb": 2,
        "slke": 2,
        "slmg": 2,
        "slna": 2,
        "slsu": 2,
        "slec": 2,
        "slca": 2,
    }
    REQUIRED_OPTIONAL_PACKAGES: ClassVar[List[str]] = ["DSSATTools"]
    _soil_classification_map: ClassVar[Mapping[str, str]] = {
        "C": "clay",
        "S": "sand",
        "L": "loam",
        "SI": "silt",
    }
    _aliases: ClassVar[Mapping[str, str]] = {"name": "pedon"}
    _skipped: ClassVar[List[str]] = ["soil_depth"]

    @staticmethod
    def _on_registration(cls):
        if SoilMatFile.URL is None:
            # Fallback to SoilGrids if the URL is not set
            cls.DEFAULT_EXTERNAL_TYPE = ISRICSoilGridsFile
        BaseSoilFile._on_registration(cls)
        for k in cls.DEPENDENT_PARAMETERS:
            if k not in cls.PARAMETER_PRECISION:
                cls.PARAMETER_PRECISION[k] = 1

    @classmethod
    def get_DSSATTools_type(cls) -> type:
        r"""Get the tool class."""
        return _import_dssattools("DSSATTools.soil").SoilProfile

    @readonly_cached_property
    def _internal_parameters(self) -> list:
        r"""list: Set of weather parameters contained by this file."""
        out = []
        for k, v in self.contents["constants"].items():
            if v is None:
                continue
            out.append(k)
        for k in self.contents["columns"].columns:
            try:
                if np.isnan(self.contents["columns"][k]).all():
                    continue
            except TypeError:
                pass
            out.append(k)
        return out

    def _get(self, name: str):
        r"""Get a parameter from the file.

        Args:
            name: Parameter name.

        Returns:
            Parameter value.

        Raises:
            KeyError: If name is not a valid parameter name.

        """
        out = super()._get(name)
        if name == "soil_clasification":
            out0 = out
            out = []
            i = 0
            while i < len(out0):
                kmax = max(
                    [k for k in self._soil_classification_map.keys()
                     if out0[i:].startswith(k)],
                    key=len)
                out.append(self._soil_classification_map[kmax])
                i += len(kmax)
            for i in range(len(out) - 1):
                if not out[i].endswith('y'):
                    out[i] += 'y'
            out = ' '.join(out)
        return out

    def _set(self, name: str, value: Any,
             allow_add: Optional[bool] = False) -> Any:
        r"""Set a parameter in the file.

        Args:
            name: Parameter name.
            value: Parameter value.
            allow_add: Allow for a new parameter value to be added.

        Raises:
            KeyError: If name is not a valid parameter name.

        """
        if name == "soil_clasification":
            value0 = value.split()
            value = []
            for v0 in value0:
                for k, v in self._soil_classification_map.items():
                    if v0.startswith(v):
                        value.append(k)
                        break
                else:
                    value.append(v0)
            value = ''.join(value)
        super()._set(name, value, allow_add=allow_add)

    @classmethod
    def _read(cls, fname: str, profile: Optional[str] = None):
        r"""Read a model input file.

        Args:
            fname: Path to file to read.
            profile: Profile to load from the file. If None, the first
                profile will be loaded.

        Returns:
            object: File contents.

        """
        SoilProfile = _import_dssattools("DSSATTools.soil").SoilProfile
        if profile is None:
            first = True
            with open(fname, 'r') as fd:
                for line in fd:
                    if not line.startswith("*"):
                        continue
                    if first:
                        first = False
                        continue
                    profile = line[1:].split(maxsplit=1)[0].strip()
                    break
        assert profile is not None
        sol = SoilProfile.from_file(profile, fname)
        return cls.tool2contents(sol)

    @classmethod
    def _write(cls, fname: str, contents):
        r"""Read a model input file.

        Args:
            fname: Path to file to read.
            contents: File contents to write.

        """
        x = cls.contents2tool(contents)
        with open(fname, 'w') as fd:
            fd.write(x._write_sol())
