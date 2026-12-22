r"""Core abstractions for simulator files, engines, and environments."""

import os
import re
import json
import time
import copy
import logging
import pprint
import datetime
import contextlib
import itertools
from collections import defaultdict
from collections.abc import Mapping, MutableMapping
from abc import ABC, abstractmethod
from typing import (
    Optional, Union, Dict, List, Tuple, Any, Iterator, ClassVar,
    Literal,
)
import numpy as np
import gymnasium as gym
from pydantic import (
    BaseModel, ConfigDict, Field, PrivateAttr, model_validator,
    field_validator)
from pydantic.fields import FieldInfo
from pydantic.json_schema import SkipJsonSchema
from pydantic_settings import CliSuppress
from . import logger, utils
from .utils import (
    cfg, promptuser, promptuser_boolean, NoDefault,
    readonly_cached_property, CachedPropertyMixin
)
from .data import BaseFile


class RecoverableError(RuntimeError):
    r"""Error that does not stop the engine."""
    pass


class ModelEngineError(RuntimeError):
    r"""Error raised by the model engine."""
    pass


class RecoverableModelEngineError(RecoverableError):
    r"""Error raised by the model engine that does not stop the engine."""
    pass


class InvalidActionError(RecoverableError):
    r"""Error raised when an action is invalid."""
    pass


class SimulatorNotInstalled(RuntimeError):
    r"""Error when the simulator is not installed."""
    pass


class SimulatorFieldInfo(FieldInfo):
    r"""FieldInfo subclass for storing simulator metadata on a field"""

    __slots__ = (
        "simulator_metadata",
    )

    def __init__(self, simulator_metadata: Any = NoDefault,
                 hidden_for_server: Optional[bool] = NoDefault,
                 server_default: Optional[Any] = NoDefault,
                 zero_indicates_null: Optional[bool] = NoDefault,
                 **kwargs: Any) -> None:
        r"""Initialize a SimulatorFieldInfo instance."""
        if simulator_metadata is NoDefault:
            simulator_metadata = {}

        def _add_field(k, v, dst=None, in_schema=False):
            r"""Add field."""
            if v is NoDefault:
                return False
            if dst is None:
                dst = simulator_metadata
            if k in dst:
                assert dst[k] == v
            dst[k] = v
            if in_schema:
                # These are variables that will need to be accessed
                # from the schema generated for a model where the
                # FieldInfo instance is not available
                kwargs.setdefault("json_schema_extra", {})
                _add_field(k, v, dst=kwargs["json_schema_extra"])
            return True

        _add_field("server_default", server_default)
        _add_field("hidden_for_server", hidden_for_server, in_schema=True)
        _add_field("zero_indicates_null", zero_indicates_null)
        self.simulator_metadata = simulator_metadata
        super().__init__(**kwargs)

    def asdict(self, make_copy: Optional[bool] = False) -> dict:
        r"""Get a dictionary representation of the field.

        Args:
            make_copy: If True, ensure that the returned dictionary
                is a copy that can be modified without modifying the
                field.

        Returns:
            dict: Dictionary field representation.

        """
        out = super().asdict()
        out["simulator_metadata"] = self.simulator_metadata
        if make_copy:
            for k in ["metadata", "simulator_metadata"]:
                out[k] = copy.deepcopy(out[k])
        return out

    @classmethod
    def fromdict(cls, src: dict):
        r"""Create a SimulatorFieldInfo instance from a dictionary
        representation (e.g. as produced by SimulatorFieldInfo.asdict.

        Args:
            src: Dictionary field representation.

        Returns:
            SimulatorFieldInfo: New field instance.

        """
        kws = src["attributes"].copy()
        for k, v in src.items():
            if k == "attributes":
                pass
            if k in ["metadata", "simulator_metadata"]:
                kws[k] = copy.deepcopy(v)
            else:
                kws[k] = v
        return cls(**kws)


def SimulatorField(simulator_metadata: Any = NoDefault,
                   **kwargs: Any) -> SimulatorFieldInfo:
    r"""Construct a simulator field.

    Args:
        simulator_metadata: Metadata associated with the field that
            can be used by the simulator.

    Returns:
        SimulatorFieldInfo: New field instance.

    """
    # Create a discarded field first to check other parameters
    field_info = SimulatorFieldInfo(
        simulator_metadata=simulator_metadata,
        **kwargs
    )
    return field_info


def InheritSimulatorField(src: FieldInfo,
                          **kwargs: Any) -> SimulatorFieldInfo:
    r"""Construct a simulator field by inheriting and modifying an
    existing field.

    Args:
        src: Existing field.
        \*\*kwargs: Additional keyword arguments are used to update the
            field.

    Returns:
        SimulatorFieldInfo: New field instance.

    """
    base = src.asdict()
    for k, v in kwargs.items():
        if k in base:
            assert k != "attributes"
            if k == "simulator_metadata":
                base[k].update(v)
            else:
                base[k] = v
        else:
            base["attributes"][k] = v
    return SimulatorFieldInfo.fromdict(base)


class ModelAction(CachedPropertyMixin):
    r"""Wrapper for a model action.

    Args:
        name: Action name.
        alias: Action alias.
        keywords: Key words or phrases identifying this action.
        cost: Action cost. If the action produces a float, this should be
            the cost per action unit.
        action_param: Parameter that action will set.
        num_levels: Number of levels that the action supports for the
            action parameter. 0 indicates a continuous action, -1
            indicates a boolean action.
        level: Explicit levels for the action parameter.
        bounds: Explicit bounds for the action parameter (numbers only).
        param_desc: Descriptions of parameters supported by the action.
        param: Values for additional parameters that should be used.
        allow_donothing: If True, the action should allow for a choice to
            do nothing.
        offset: Action offset when part of a discrete set.
        is_control: True if the action is a simulation control.

    """
    ACTION_SCHEMA = {
        "type": "object",
        "properties": {
            "description": {"type": "string"},
            "alias": {"type": "string"},
            "keywords": {
                "type": "array",
                "items": {"type": "string"},
            },
            "cost": {"type", "number"},
            "action_param": {
                "type": ["string", "null"],
            },
            "num_levels": {"type": "integer"},
            "levels": {
                "type": "array",
                "items": {"type": ["number", "string"]},
            },
            "bounds": {
                "type": "array",
                "items": [{"type": "number"}, {"type": "number"}],
            },
            "param_desc": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",  # "schema" for yggdrasil_rapidjson
                    "properties": {
                        "type": {"type": "string"},
                        "enum": {"type": "array"},
                        "min": {"type": "number"},
                        "max": {"type": "number"},
                        "units": {"type": "string"},
                        "ndim": {"type": "integer"},
                        "dtype": {"type": "string"},
                    },
                },
            },
            "param": {"type": "object"},
        },
        "additionalProperties": False,
        "required": ["description", "action_param", "num_levels"],
    }

    def __init__(
            self,
            name: str, description: str,
            alias: Optional[str] = None,
            keywords: Optional[List[str]] = None,
            cost: Optional[float] = None,
            action_param: Optional[str] = None,
            num_levels: Optional[int] = 0,
            levels: Optional[List[Union[str, float, np.ndarray]]] = None,
            bounds: Optional[Union[Tuple[float, float],
                                   Tuple[np.ndarray, np.ndarray]]] = None,
            param_desc: Optional[dict] = None,
            param: Optional[dict] = None,
            allow_donothing: Optional[bool] = True,
            offset: Optional[int] = 0,
            is_control: Optional[bool] = False,
    ) -> None:
        r"""Initialize a model action.

        Args:
            name: Action name.
            description: Action description.
            alias: Action alias.
            keywords: Key words or phrases identifying this action.
            cost: Action cost. If the action produces a float, this
                should be the cost per action unit.
            action_param: Parameter that action will set.
            num_levels: Number of levels that the action supports for
                the action parameter. 0 indicates a continuous action,
                -1 indicates a boolean action.
            levels: Explicit levels for the action parameter.
            bounds: Explicit bounds for the action parameter (numbers
                only).
            param_desc: Descriptions of parameters supported by the
                action.
            param: Values for additional parameters that should be used.
            allow_donothing: If True, the action should allow for a
                choice to do nothing.
            offset: Action offset when part of a discrete set.
            is_control: True if the action is a simulation control.

        """
        self.name = name
        self.description_fstring = description
        self.alias = alias
        self.keywords = keywords.copy() if keywords else []
        self.cost = cost
        self.action_param = action_param
        self.action_param_desc = None
        self.param_desc = param_desc or {}
        self.param = {}
        self.allow_donothing = allow_donothing
        self.offset = offset
        self.is_control = is_control
        self.num_levels = len(levels) if levels else num_levels
        if self.num_levels != -1:
            assert action_param is not None
            self.action_param_desc = self.param_desc[action_param]
            if "enum" in self.action_param_desc and levels is None:
                levels = self.action_param_desc["enum"]
                self.num_levels = len(levels)
        self._levels = levels
        self._bounds = bounds
        if param:
            self.set_param(param)
        super().__init__()

    @readonly_cached_property
    def additional_param(self) -> list:
        r"""list: Set of additional parameters."""
        return [k for k in self.param_desc.keys()
                if k != self.action_param]

    @readonly_cached_property
    def additional_param_args(self) -> list:
        r"""Set of additional parameter arguments."""
        if not self.param:
            return []
        out = [self.param.get(k, self.param_desc[k].get("default", None))
               for k in self.additional_param]
        while out[-1] is None:
            out = out[:-1]
        if None in out:
            idx_first = out.index(None)
            missing = [
                self.additional_param[i - 1]
                for i, x in enumerate(out) if x is None
            ]
            later = [
                self.additional_param[i - 1]
                for i, x in enumerate(out)
                if x is not None and i > idx_first
            ]
            raise InvalidActionError(
                f"Missing optional parameters ({missing}) "
                f"required to be able to provide those "
                f"that occur later in the order ({later})"
            )
        return out

    @readonly_cached_property
    def bounds(self) -> Optional[tuple]:
        r"""tuple: Minimum and maximum bounds for action value."""
        if self._bounds:
            return self._bounds
        if self.num_levels == -1:
            return None
        if not self.numeric:
            return None
        if self._bounds:
            xmin, xmax = self._bounds[:]
        else:
            xmin = self.action_param_desc.get("min", -np.inf)
            xmax = self.action_param_desc.get("max", np.inf)
        le = xmin
        re = xmax
        if not isinstance(le, np.ndarray):
            le = np.empty(self.shape, dtype=self.dtype)
            le.fill(xmin)
        if not isinstance(re, np.ndarray):
            re = np.empty(self.shape, dtype=self.dtype)
            re.fill(xmax)
        return (le, re)

    @readonly_cached_property
    def levels(self) -> Optional[list]:
        r"""list: Set of discrete levels for the action."""
        if self._levels:
            return self._levels
        if self.num_levels == 0 or self.num_levels == -1:
            return None
        if any(any(x == -np.inf) or any(x == np.inf)
               for x in self.bounds):
            raise InvalidActionError(
                f"Error parsing description of action \"{self.name}\". "
                f"Cannot create discrete levels for an infinite "
                f"action space. The bounds for action space parameter "
                f"\"{self.action_param}\" are {self.bounds}."
            )
        if (not self.allow_donothing) and all(self.bounds[0] == 0):
            out = np.linspace(
                self.bounds[1] / self.num_levels,
                self.bounds[1], self.num_levels
            ).tolist()
        else:
            out = np.linspace(
                self.bounds[0], self.bounds[1], self.num_levels
            ).tolist()
        return [
            np.array(x, dtype=self.dtype)
            for x in out
        ]

    @readonly_cached_property
    def numeric(self) -> bool:
        r"""bool: True if the action is numeric."""
        return (self.action_param_desc
                and self.action_param_desc["type"] == "number")

    @readonly_cached_property
    def ndim(self) -> int:
        r"""int: Number of dimensions in the action parameter."""
        if not self.numeric:
            return None
        return self.action_param_desc.get("ndim", 1)

    @property
    def shape(self) -> tuple:
        r"""tuple: Shape of action parameter."""
        return (self.ndim, )

    @readonly_cached_property
    def dtype(self) -> type:
        r"""dtype: Data type of the action parameter."""
        if not self.numeric:
            return None
        return self.action_param_desc.get("dtype", np.float64)

    @readonly_cached_property
    def choices(self) -> list:
        r"""list: Set of choices."""
        if self.num_levels == 0:
            return []
        elif self.num_levels == -1:
            return [False, True] if self.allow_donothing else [True]
        # TODO: Add do nothing case for strings?
        return self.levels

    def set_param(self, param: dict,
                  src: Optional[str] = "set_param") -> None:
        r"""Update the action parameters.

        Args:
            param: Action parameters.
            src: Description of how the parameter is being updated for
                logging parameter conflicts.

        """
        invalid = []
        for k, v in param.items():
            if k not in self.param_desc or k == self.action_param:
                invalid.append(k)
                continue
            if k in self.param and self.param[k] != v:
                logger.warning(
                    f"Parameter \"{k}\" specified via {src} "
                    f"conflicts with the action parameter for the "
                    f"\"{self.name}\" action. The {src} value {v} "
                    f"will be used and the action parameter value "
                    f"{self.param[k]} will be discarded"
                )
            self.param[k] = v
        if invalid:
            raise KeyError(f"Invalid parameters provided for action "
                           f"\"{self.name}\": {invalid}")
        assert self.action_param not in self.param
        self._clear_cached_properties()

    def scale_action_amounts(self, scale: Union[int, float]) -> None:
        r"""Scale action limits/levels.

        Args:
            scale: Amount to scale values by.

        """
        assert self.numeric
        if self._levels:
            self._levels = [scale * x for x in self._levels]
        else:
            self._bounds = (self.bounds[0], scale * self.bounds[1])
        self._clear_cached_properties()

    @property
    def num_choices(self) -> int:
        r"""int: Number of discrete choices allowed for this action."""
        return len(self.choices)

    @property
    def discrete(self) -> bool:
        r"""bool: True if the action is discrete."""
        return (self.num_levels != 0)

    @property
    def boolean(self) -> bool:
        r"""bool: True if the action is boolean."""
        return (self.num_levels == -1)

    @readonly_cached_property
    def example_value(self) -> Any:
        r"""object: Example action value."""
        if self.num_levels == 0:
            for x in self.bounds[::-1]:
                if not (any(x == -np.inf) or any(x == np.inf)):
                    return x
            return 0.0
        elif self.num_levels == -1:
            return True
        return self.levels[-1]

    @readonly_cached_property
    def example_args(self) -> tuple:
        r"""tuple: Example action args."""
        return self.value2args(self.example_value)

    @readonly_cached_property
    def example_description(self) -> str:
        r"""str: Example action description."""
        return self.format_description(value=self.example_value)

    @readonly_cached_property
    def description(self) -> str:
        r"""str: Description of the action set."""
        return self.format_description()

    @readonly_cached_property
    def description_regex(self) -> str:
        r"""str: Regex string for parsing descriptions."""
        return self.format_description_regex()

    @readonly_cached_property
    def space(self) -> gym.spaces.space.Space:
        r"""gym.spaces.space.Space: Action space."""
        if self.num_levels == 0:
            return gym.spaces.Box(
                shape=self.shape,
                dtype=self.dtype,
                low=self.bounds[0],
                high=self.bounds[1],
            )
        return gym.spaces.Discrete(self.num_choices)

    def combine_args_and_kwargs(self, args: tuple, kwargs: dict) -> dict:
        r"""Combine positional and keyword arguments into a single dict
        for the action based on the available action parameters.

        Args:
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            dict: Combined keyword arguments.

        """
        if len(args) > len(self.param_desc):
            raise InvalidActionError(
                f"Tool many ({len(args)}) parameters provided for "
                f"action ({self.name}). Valid parameters: "
                f"{list(self.param_desc.keys())}")
        kws = {}
        for k, v in kwargs.items():
            if k not in self.param_desc:
                raise InvalidActionError(
                    f"Invalid parameter \"{k}\" provided for action "
                    f"\"{self.name}\". Valid parameters: "
                    f"{list(self.param_desc.keys())}")
            kws[k] = v
        for k, v in zip(self.param_desc.keys(), args):
            if k in kws:
                raise InvalidActionError(
                    f"\"{k}\" parameter for action \"{self.name}\" "
                    f"provided as both a positional and keyword "
                    f"argument")
            kws[k] = v
        for k, v in self.param.items():
            kws.setdefault(k, v)
        # TODO: Validate param against schema?
        # for k, v in kws.items():
        #     rj.validate(self.param_desc[k], v)
        return kws

    def args2cost(self, args: tuple) -> float:
        r"""Convert a set of action arguments to the action cost.

        Args:
            args: Action arguments.

        Returns:
            float: Cost of the action.

        """
        # TODO: Allow different costs for different string choices or
        #   optional param?
        if self.cost is None:
            return 0.0
        if not (self.action_param_desc
                and self.action_param_desc["type"] == "number"):
            return self.cost
        return self.cost * args[0]

    def description2action(self, description: str) -> Union[int, np.ndarray]:
        r"""Parse a description to get an action ID.

        Args:
            description: Action description.

        Returns:
            object: Action ID.

        """
        return self.value2action(self.description2value(description))

    def search_description(self, description: str) -> re.Match:
        r"""Search a description for a match to this action using regex.

        Args:
            description: Action description.

        Returns:
            re.Match: Search result.

        """
        return re.search(self.description_regex, description)

    def fuzzy_search_description(self, description: str) -> Any:
        r"""Search a description for a match to this action by looking
        for keywords.

        Args:
            description: Action description.

        Returns:
            object: Value from fuzzy search.

        """
        desc = description.lower()
        if (((self.numeric or self.boolean)
             and (self.name.lower() in desc
                  or any(k.lower() in desc for k in self.keywords)))):
            if self.boolean:
                return True
            amount_match = re.search(r"(\d+\.?\d*)", description)
            if amount_match:
                return self.dtype(amount_match.group(1))
        raise InvalidActionError(f"Failed to parse description "
                                 f"via fuzzy search: "
                                 f"\"{description}\"")

    def match2value(self, match: re.Match) -> Any:
        r"""Convert a regex search result into an action value.

        Args:
            match: Regex search result.

        Returns:
            object: Action value.

        """
        if match:
            if self.boolean:
                return True
            value = match.groupdict()[self.action_param]
            if self.numeric:
                if self.ndim == 1:
                    value = self.dtype(value)
                else:
                    value = np.array([
                        self.dtype(x) for x in
                        value.strip("[").strip("]").split(",")
                    ])
            return value
        if self.boolean and False in self.choices:
            return False
        raise InvalidActionError("No match")

    def description2value(self, description: str) -> Any:
        r"""Parse a description for a action value.

        Args:
            description: Action description.

        Returns:
            object: Action value.

        """
        match = self.search_description(description)
        if match:
            return self.match2value(match)
        raise InvalidActionError(f"Failed to parse description "
                                 f"via regex: \"{description}\"")

    def value2action(self, value: Any) -> Union[int, np.ndarray]:
        r"""Convert an action value into an action ID.

        Args:
            value: Action value.

        Returns:
            int, np.ndarray: Action ID.

        """
        if self.num_levels == 0:
            if not isinstance(value, np.ndarray):
                value = np.array([value], dtype=self.dtype)
            assert value.shape == self.shape
            assert value.dtype == self.dtype
            return value
        if value in self.choices:
            return self.choices.index(value) + self.offset
        if isinstance(value, (float, int, np.ndarray)) and self.numeric:
            diff = np.array(self.choices) - value
            diff = (
                np.abs(diff) if self.ndim == 1
                else np.linalg.norm(diff, axis=1)
            )
            assert len(diff) == self.ndim
            return self.offset + np.argmin(diff)
        raise InvalidActionError(f"{value} is not a valid choice")

    def action2value(self, action: Union[int, np.ndarray]) -> Any:
        r"""Convert an action ID into a parameter value.

        Args:
            action: Action ID.

        Returns:
            object: Parameter value.

        """
        if self.num_levels == 0:
            if not isinstance(action, np.ndarray):
                raise InvalidActionError(
                    f"Continuous action {self.name} requires a "
                    f"np.ndarray action ID, not {type(action)}"
                 )
            if action.dtype != self.dtype:
                raise InvalidActionError(
                    f"Continuous action {self.name} requires a "
                    f"np.ndarray action ID with dtype {self.dtype}, "
                    f"not {action.dtype}"
                )
            if action.shape != self.shape:
                raise InvalidActionError(
                    f"Continuous action {self.name} requires a "
                    f"np.ndarray action ID "
                    f"with shape {self.shape}, not {action.shape}"
                )
            return action
        if not isinstance(action, (int, np.integer)):
            raise InvalidActionError(
                f"Discrete action {self.name} requires an integer "
                f"action ID, not {type(action)}"
            )
        action_rel = action - self.offset
        if action_rel < 0 or action_rel >= self.num_choices:
            raise InvalidActionError(
                f"Discrete action {self.name} requires an integer "
                f"with the range [{self.offset}, "
                f"{self.offset + self.num_choices}), "
                f"not {action}"
            )
        return self.choices[action_rel]

    def value2args(self, value: Any) -> tuple:
        r"""Convert an action value to arguments.

        Args:
            value: Action value.

        Returns:
            tuple: Action arguments.

        """
        if self.boolean:
            assert value is True
            return tuple([] + self.additional_param_args)
        if self.numeric and isinstance(value, np.ndarray):
            return tuple(value.tolist() + self.additional_param_args)
        return tuple([value] + self.additional_param_args)

    def action2description(
            self, action: Union[int, np.ndarray]) -> str:
        r"""Convert an action ID into a natural language description.

        Args:
            action: Action ID.

        Returns:
            str: Action description.

        """
        return self.format_description(value=self.action2value(action))

    def action2args(
            self, action: Union[int, np.ndarray]) -> tuple:
        r"""Convert an action ID into arguments that can be passed to
        BaseModelEngine.act.

        Args:
            action: Action ID.

        Returns:
            tuple: Parameter act arguments.

        """
        return self.value2args(self.action2value(action))

    @classmethod
    def _format_value(cls, value) -> str:
        r"""Format a single value for inclusion in a description.

        Args:
            value: Value to format.

        Returns:
            str: Formatted value.

        """
        if isinstance(value, str):
            return value
        elif isinstance(value, float):
            return f"{value:.1f}"
        elif isinstance(value, list):
            return cls._format_choice_list(value)
        elif isinstance(value, np.ndarray):
            if len(value) == 1:
                return cls._format_value(value[0])
            return (
                "[" + ", ".join(cls._format_value(x) for x in value)
                + "]"
            )
        raise NotImplementedError(type(value))

    @classmethod
    def _format_choice_list(cls, values: list) -> str:
        r"""Format a list of choices as a natural language string.

        Args:
            values: Values to format.

        Returns:
            str: Formatted choice list.

        """
        if not values:
            return ""
        values = [cls._format_value(v) for v in values]
        if len(values) == 1:
            return values[0]
        if len(values) == 2:
            return f"{values[0]} or {values[1]}"
        return f"{', '.join(values[:-1])}, or {values[-1]}"

    def format_description(
            self, value: Optional[Any] = None,
            param: Optional[dict] = None,
    ) -> str:
        r"""Format a description of the action.

        Args:
            value: Action value to include in the description.
            param: Alternate action parameter values to include in the
                description.

        Returns:
            str: Formatted action description.

        """
        if value is None:
            if self.num_levels == 0:
                if self.ndim == 1:
                    value = f"{self.bounds[0][0]} to {self.bounds[1][0]}"
                else:
                    value = f"{self.bounds[0]} to {self.bounds[1]}"
            elif self.num_levels == -1:
                value = True
            else:
                value = self.levels
        kws = dict(self.param, **(param or {}))
        if self.num_levels == -1:
            if value is False:
                return ""
            assert value in [None, True]
        else:
            kws.setdefault(self.action_param, value)
        for k, v in self.param_desc.items():
            if "units" in v:
                kws.setdefault(f"{k}_units", v["units"])
            kws.setdefault(k, v.get("default", ""))
        out = self.description_fstring.format(**{
            k: self._format_value(v)
            for k, v in kws.items()
        })
        while "  " in out:
            out = out.replace("  ", " ")  # Collapse extra whitespace
        if not out.endswith("."):
            out += "."
        return out

    @classmethod
    def _param2regex(cls, desc: dict) -> str:
        r"""Create a regex string for matching a parameter value.

        Args:
            desc: Parameter description.

        Returns:
            str: Regex string for matching the parameter.

        """
        if desc["type"] == "string":
            if "enum" in desc:
                return "|".join(f"(?:{x})" for x in desc["enum"])
            return ".+?"
        elif desc["type"] == "number":
            out = r"\d+(?:\.\d+)?"
            ndim = desc.get("ndim", 1)
            if ndim > 1:
                out = r"\[\s*" + r"\s*\,\s*".join(ndim * [out]) + r"\s*\]"
            return out
        raise NotImplementedError(
            f"Regex for parameter type {desc['type']}")

    def format_description_regex(
            self,
            param: Optional[dict] = None,
            param_regex: Optional[dict] = None,
    ) -> str:
        r"""Create a regex string for extracting parameters from an
        action description.

        Args:
            param: Parameter values that should be included in the
                description regex as constants.
            param_regex: Regex strings for parameters that should be
                matched in the description regex.

        Returns:
            str: Description regex.

        """
        param = dict(
            self.param, **(param.copy() if param is not None else {})
        )
        param_regex = param_regex.copy() if param_regex else {}
        placeholders = {}
        for k, v in self.param_desc.items():
            if k in param or k in param_regex:
                continue
            param_regex[k] = self._param2regex(v)
        for k, v in param_regex.items():
            kph = k.upper()
            assert kph not in self.description_fstring
            placeholders[kph] = '(?P<' + k + '>' + v + ')'
            param[k] = kph
        out = re.escape(self.format_description(param=param))
        for k, v in placeholders.items():
            out = out.replace(k, v)
        return out

    @readonly_cached_property
    def constraint(self) -> str:
        r"""str: String describing any constraints."""
        out = ""
        if self.num_levels == 0:
            cond = []
            # TODO: Better handling of ndim > 1
            if any(self.bounds[0] != -np.inf):
                le = self.bounds[0][0] if self.ndim == 1 else self.bounds[0]
                cond.append(f"greater than {le}")
            if any(self.bounds[1] != np.inf):
                re = self.bounds[1][0] if self.ndim == 1 else self.bounds[1]
                cond.append(f"less than {re}")
            if len(cond) == 1:
                out = f"must be {cond[0]}"
            elif len(cond) == 2:
                out = f"must be {cond[0]} and {cond[1]}"
            return out
        elif self.num_levels == -1:
            pass
        else:
            out = (
                "must be one of "
                + self._format_choice_list(self.levels)
            )
        return out


class DoNothingModelAction(ModelAction):
    r"""Specific case of a model action to do nothing."""

    def __init__(
            self,
            name: Optional[str] = "donothing",
            description: Optional[str] = "Do nothing.",
            keywords: Optional[list] = [
                "do nothing", "take no action"
            ]) -> None:
        r"""Initialize a do-nothing model action.

        Args:
            name: Action name.
            description: Action description.
            keywords: Key words or phrases identifying this action.

        """
        super().__init__(
            name,
            description=description,
            num_levels=-1,
            allow_donothing=False,
            keywords=keywords,
        )


class ModelActionSet(CachedPropertyMixin):
    r"""Set of model actions.

    Args:
        action_map: Mapping between action names and descriptions.
        num_levels: Number of levels per action if not specified in
            action_map (0 for continuous, -1 for boolean).
        allow_donothing: Include non-action as a possible action.
        exclusive: Don't allow more than one action per step.
        default_action_map: Mapping of default action descriptions that
            should be used to fill in missing information in action_map.
        param: Action parameters to use keyed to action names.

    """

    def __init__(
            self, action_map: dict,
            num_levels: Optional[int] = 0,
            allow_donothing: Optional[bool] = True,
            exclusive: Optional[bool] = True,
            default_action_map: Optional[dict] = None,
            param: Optional[dict] = None,
    ) -> None:
        r"""Initialize a set of model actions.

        Args:
            action_map: Mapping between action names and descriptions.
            num_levels: Number of levels per action if not specified in
                action_map (0 for continuous, -1 for boolean).
            allow_donothing: Include non-action as a possible action.
            exclusive: Don't allow more than one action per step.
            default_action_map: Mapping of default action descriptions
                that should be used to fill in missing information in
                action_map.
            param: Action parameters to use keyed to action names.

        """
        if not action_map:
            allow_donothing = False
        self.actions = {}
        self.num_levels = num_levels
        self.allow_donothing = allow_donothing
        self.exclusive = exclusive
        if self.exclusive and self.allow_donothing:
            self.actions[""] = DoNothingModelAction()
        self.action_allow_donothing = (
            self.allow_donothing and (not self.exclusive)
        )
        default_action_map = default_action_map or {}
        param = param or {}
        for action, desc in action_map.items():
            if isinstance(desc, ModelAction):
                self.actions[action] = desc
                continue
            kws = desc.copy()
            kws.setdefault("num_levels", self.num_levels)
            if action in default_action_map:
                for k, v in default_action_map[action].items():
                    kws.setdefault(k, v)
            if action in param:
                kws["param"] = param["action"]
            self.actions[action] = ModelAction(
                action, allow_donothing=self.action_allow_donothing,
                **kws)
        super().__init__()
        self._on_edit_actions(in_init=True)

    @classmethod
    def create(cls, action_map: Union["ModelActionSet", dict],
               **kwargs: Any) -> "ModelActionSet":
        r"""Create a ModelActionSet from a dictionary. If an existing
        ModelActionSet instance is provided, it is returned.

        Args:
            action_map: Existing ModelActionSet or dictionary.
            **kwargs: Additional keyword arguments are passed to the
                constructor if action_map is not a ModelActionSet
                instance.

        Returns:
            ModelActionSet instance.

        """
        if isinstance(action_map, ModelActionSet):
            # for k, v in kwargs.items():
            #     assert getattr(action_map, k, None) == v
            return action_map
        return cls(action_map, **kwargs)

    def __getitem__(self, k: str) -> ModelAction:
        r"""Get an action by name."""
        return self.actions[k]

    def __contains__(self, k: str) -> bool:
        r"""Check if an action is in the set."""
        return k in self.actions

    def items(self) -> Any:
        r"""Action items."""
        return self.actions.items()

    def keys(self) -> Any:
        r"""Action keys."""
        return self.actions.keys()

    def values(self) -> Any:
        r"""Action values."""
        return self.actions.values()

    def pop(self, k: str, default: Any = NoDefault) -> Any:
        r"""Remove an action."""
        if k in self.actions:
            out = self.actions.pop(k)
            self._on_edit_actions()
            return out
        if default is NoDefault:
            raise KeyError(k)
        return default

    def _on_edit_actions(self, in_init: bool = False) -> None:
        r"""Update action offsets after the set is edited.

        Args:
            in_init: If True, cached properties are not cleared.

        """
        if self.exclusive and self.discrete:
            nprev = 0
            for desc in self.actions.values():
                desc.offset = nprev
                nprev += desc.num_choices
        if in_init:
            return
        self._clear_cached_properties()

    def set_param(self, param: dict, action: Optional[str] = None,
                  src: Optional[str] = "set_param") -> None:
        r"""Update the action parameters that match the provided keywords.

        Args:
            param: Action parameters.
            action: Name of the action that should be updated. If not
                provided, all actions with matching parameters will be
                updated.
            src: Description of how the parameter is being updated for
                logging parameter conflicts.

        """
        if not param:
            return
        if action:
            self.actions[action].set_param(param, src=src)
            self._on_edit_actions()
            return
        update = False
        for action, desc in self.actions.items():
            iparam = {
                k: v for k, v in param.items()
                if k in desc.param_desc and k != desc.action_param
            }
            if iparam:
                update = True
                desc.set_param(iparam, src=src)
        if update:
            self._on_edit_actions()

    def scale_action_amounts(self, scale: Union[int, float]) -> None:
        r"""Scale action limits/levels.

        Args:
            scale: Amount to scale values by.

        """
        updated = False
        for v in self.actions.values():
            if not v.numeric:
                continue
            v.scale_action_amounts(scale)
            updated = True
        if updated:
            self._on_edit_actions()

    @readonly_cached_property
    def action_order(self) -> list:
        r"""list: Order of actions for indexing."""
        if self.exclusive and self.discrete:
            out = []
            for name, desc in self.actions.items():
                out += desc.num_choices * [name]
            return out
        return list(self.actions.keys())

    @readonly_cached_property
    def num_choices(self) -> int:
        r"""int: Number of discrete choices allowed for this action."""
        return sum(x.num_choices for x in self.actions.values())

    @readonly_cached_property
    def ndim(self) -> int:
        r"""int: Number of dimensions."""
        return sum(
            1 if x.discrete else x.ndim
            for x in self.actions.values()
        )

    @readonly_cached_property
    def discrete(self) -> bool:
        r"""bool: True if the action is discrete."""
        return all(x.discrete for x in self.actions.values())

    @readonly_cached_property
    def donothin_action(self) -> Any:
        r"""object: Action ID to do nothing."""
        if not self.allow_donothing:
            return None
        if not self.exclusive:
            return {}
        if self.discrete:
            return 0
        return (0, 0)

    @readonly_cached_property
    def example_value(self) -> dict:
        r"""object: Example action value."""
        if self.exclusive:
            last = self.actions[self.action_order[-1]]
            return {last.name: last.example_value}
        return {
            k: v.example_value for k, v in self.actions.items()
        }

    @readonly_cached_property
    def example_args(self) -> dict:
        r"""dict: Example action args."""
        return self.value2args(self.example_value)

    @readonly_cached_property
    def example_description(self) -> str:
        r"""str: Example action description."""
        return self.format_description(value=self.example_value)

    @readonly_cached_property
    def description_lines(self) -> list:
        r"""list: Lines describing the action set."""
        return self.format_description(return_lines=True)

    @readonly_cached_property
    def description(self) -> str:
        r"""str: Description of the action set."""
        return "\n".join(self.description_lines)

    @readonly_cached_property
    def space(self) -> gym.spaces.space.Space:
        r"""gym.spaces.space.Space: Action space."""
        if self.exclusive:
            if self.discrete:
                return gym.spaces.Discrete(self.num_choices)
            else:
                return gym.spaces.OneOf([
                    desc.space for desc in self.actions.values()
                ])
        return gym.spaces.Dict({
            action: desc.space
            for action, desc in self.actions.items()
        })

    def description2action(self, description: str) -> Union[int, tuple, dict]:
        r"""Parse a description to get an action ID.

        Args:
            description: Action description.

        Returns:
            object: Action ID.

        """
        return self.value2action(self.description2value(description))

    def description2value(self, description: str) -> dict:
        r"""Parse a description for a action value.

        Args:
            description: Action description.

        Returns:
            dict: Action value map.

        """
        out = {}
        for k, v in self.actions.items():
            match = v.search_description(description)
            if not match:
                continue
            out[k] = v.match2value(match)
            if self.exclusive:
                return out
            description = (
                description[:match.start(0)] + description[match.end(0):]
            ).strip()
            if not description:
                break
        if (not description) and (not self.exclusive):
            return out
        parts = (
            [description] if self.exclusive
            else [x + '.' for x in description.split('. ')]
        )
        matches = [{} for _ in parts]
        for i, description in enumerate(parts):
            for k, v in self.actions.items():
                if k in out:
                    continue
                try:
                    matches[i][k] = v.fuzzy_search_description(
                        description)
                except InvalidActionError:
                    continue
        errors = []
        for k in self.actions.keys():
            idx = [i for i, match in enumerate(matches)
                   if k in match]
            if len(idx) > 1:
                errors.append(
                    f"Action \"{k}\" matched more than one part of "
                    f"the description:\n    "
                    + "\n    ".join(f"\"{parts[i]}\"" for i in idx)
                )
        for i, match in enumerate(matches):
            if len(match) == 0:
                errors.append(
                    f"No action matches this part of the description "
                    f"\"{parts[i]}\""
                )
            elif len(match) == 1:
                out.update(match)
            else:
                errors.append(
                    f"More than one action {list(match.keys())} "
                    f"matches the same part of the description: "
                    f"\"{parts[i]}\""
                )
        if errors:
            raise InvalidActionError(
                "Failed to parse description:\n  - "
                + "\n  - ".join(errors))
        return out

    def value2action(self, value: dict) -> Union[int, tuple, dict]:
        r"""Convert an action value into an action ID.

        Args:
            value: Action value map.

        Returns:
            int, tuple, dict: Action ID.

        """
        action = {
            k: self.actions[k].value2action(v)
            for k, v in value.items()
        }
        if not self.exclusive:
            return action
        assert len(value) == 1
        name, action = list(action.items())[0]
        if self.discrete:
            return action
        else:
            return (self.action_order.index(name), action)

    def action2value(
            self,
            action: Union[int, tuple, dict, np.ndarray]) -> dict:
        r"""Convert an action ID into a map of action values.

        Args:
            action: Action ID.

        Returns:
            dict: Action value map.

        """
        if self.exclusive:
            if self.discrete:
                if not isinstance(action, (int, np.integer)):
                    raise InvalidActionError(
                        f"An exclusive, discrete set of actions "
                        f"requires an integer action ID, not "
                        f"{type(action)}"
                    )
                name = self.action_order[action]
                action = {name: action}
            else:
                if not isinstance(action, tuple):
                    raise InvalidActionError(
                        f"An exclusive, mixed (discrete & continous) "
                        f"set of actions requires a tuple action ID, "
                        f"not {type(action)}"
                    )
                name = self.action_order[action[0]]
                action = {name: action[1]}
        if isinstance(action, np.ndarray):
            if len(action) != self.ndim:
                raise InvalidActionError(
                    f"A non-exclusive set of actions requires a "
                    f"np.ndarray action ID with {self.ndim} "
                    f"elements, not {len(action)}"
                )
            out = {}
            pos = 0
            for k, v in self.action.items():
                if v.discrete:
                    x = action[pos]
                    pos += 1
                else:
                    x = action[pos:(pos + v.ndim)]
                    pos += v.ndim
                out[k] = v.action2value(x)
            return out
        if not isinstance(action, dict):
            raise InvalidActionError(
                f"A non-exclusive set of actions requires a dict "
                f"action ID, not {type(action)}"
            )
        return {
            k: self.actions[k].action2value(v)
            for k, v in action.items()
        }

    def value2args(self, value: dict) -> Dict[str, tuple]:
        r"""Convert an action value map to an argument map.

        Args:
            value: Action value.

        Returns:
            dict: Action argument map.

        """
        out = {}
        for k, v in value.items():
            if self.actions[k].boolean and v is False:
                continue
            if isinstance(self.actions[k], DoNothingModelAction):
                continue
            out[k] = self.actions[k].value2args(v)
        return out

    def action2description(
            self, action: Union[int, tuple, dict, np.ndarray]) -> str:
        r"""Convert an action ID into a natural language description.

        Args:
            action: Action ID.

        Returns:
            str: Action description.

        """
        return self.format_description(value=self.action2value(action))

    def action2args(
            self, action: Union[int, tuple, dict, np.ndarray]) -> dict:
        r"""Convert an action ID into a parameter argument map for
        actvars.

        Args:
            action: Action ID.

        Returns:
            dict: Parameter to argument map.

        """
        return self.value2args(self.action2value(action))

    def format_description(
            self, value: Optional[dict] = None,
            return_lines: Optional[bool] = False,
    ) -> str:
        r"""Format a description of the action.

        Args:
            value: Action value to include in the description.
            return_lines: If True, return a list of lines instead of a
                merged string.

        Returns:
            str: Formatted action description. A list will be returned
                if return_lines is True.

        """
        lines = []
        if value is None:
            if self.exclusive:
                lines.append(
                    "Available actions (pick exactly one):")
            else:
                lines.append(
                    "Available actions (include instructions for each):")
            lines += [
                "- " + v.format_description()
                for v in self.actions.values()
            ]
        else:
            if self.exclusive:
                assert len(value) == 1
            lines += [
                self.actions[k].format_description(value=v)
                for k, v in value.items()
            ]
            lines = [" ".join(lines)]  # Multiple actions
        return lines if return_lines else "\n".join(lines)


class BaseModelFile(BaseFile):
    r"""Base class for managing model input files."""

    CATEGORY: ClassVar[str] = "input"

    @readonly_cached_property
    @abstractmethod
    def is_interactive(self) -> bool:
        r"""bool: True if the model file is interactive."""
        raise NotImplementedError  # pragma: no cover

    @BaseFile.parameter_property
    def output_vars(self) -> list:
        r"""list: Output variables."""
        return []

    def make_interactive(self, actions: list) -> None:
        r"""Modify this file to make it interactive.

        Args:
            actions: List of actions that should be enabled.

        """
        if self.is_interactive:
            logger.warning(
                f"Source model file \"{self.fname}\" is already "
                f"interactive"
            )
            return
        with self.prevent_overwrite(suffix="-Interactive"):
            self._make_interactive(actions)

    @abstractmethod
    def _make_interactive(self, actions: list):
        r"""Modify this file to make it interactive.

        Args:
            actions: List of actions that should be enabled.

        """
        raise NotImplementedError  # pragma: no cover

    @classmethod
    @abstractmethod
    def create_from_parameters(cls, dst: Optional[str | None] = None,
                               directory: Optional[str | None] = None,
                               interactive: Optional[bool] = False,
                               actions: Optional[List[str] | None] = None,
                               **kwargs: Any) -> "BaseModelFile":
        r"""Create an input model file for a given set of parameters.

        Args:
            dst: Path to the location where the generated file should
                be saved.
            directory: Directory where the generated file should be
                saved (only used if dst is not provided).
            interactive: If True, make the file interactive.
            actions: Interactive actions that should be added.
            \*\*kwargs: Additional keyword arguments are treated as
                parameter key/value pairs.

        Returns:
            BaseModelFile: Constructed model input file.

        """
        raise NotImplementedError  # pragma: no cover


class _SimulatorEngineMeta(type(BaseModel)):
    r"""Metaclass to add simulator field annotations."""

    def __new__(mcs, name: str, bases: Tuple[type, ...],
                namespace: Dict[str, Any], **kwargs: Any):
        r"""Create and return a new instance."""
        cls = super().__new__(mcs, name, bases, namespace, **kwargs)
        if namespace.get("_SIMULATOR_FIELD_ANNOTATIONS", None):
            for k, v in namespace["_SIMULATOR_FIELD_ANNOTATIONS"].items():
                cls.model_fields[k] = InheritSimulatorField(
                    cls.model_fields[k],
                    simulator_metadata=v)
        if hasattr(cls, "EXPLICIT_PARAM"):
            cls.EXPLICIT_PARAM += [k for k in cls.parameter_fields()
                                   if k not in cls.EXPLICIT_PARAM]
        return cls


class BaseSchedule(BaseModel, MutableMapping):
    r"""Class for storing a mapping between times/dates and one or more
    records associated with each time/date.

    Records can be read from/written to JSON files and individual
    records can be added, retrieved, and iterated over in chronological
    order.

    """

    records: Optional[MutableMapping[datetime.datetime, List[Any]]] = Field(
        default_factory=lambda: defaultdict(lambda: []),
        description=(
            "Mapping between time/date and descriptions of one or more "
            "records for that time/date"
        ),
    )

    @field_validator('records', mode='before')
    @classmethod
    def transform_records(cls, v: Any) -> Any:
        r"""Validate/normalize records input.

        If a mapping, the keys are validated/normalized as times and
        the values are validated/normalized as lists of records.

        Args:
            v: Records input to validate.

        Returns:
            Normalized mapping between times and lists of records.

        """
        if isinstance(v, Mapping):
            out = defaultdict(lambda: [])
            for k, records in v.items():
                k = cls.validate_time(k)
                for x in records:
                    out[k].append(cls.validate_record(x))
            return out
        return v

    @classmethod
    def validate_time(cls, time: str | datetime.datetime) -> datetime.datetime:
        r"""Validate/normalize a time.

        Args:
            time: Time to validate.

        Returns:
            Validated time.

        """
        if isinstance(time, str):
            return datetime.datetime.fromisoformat(time)
        assert isinstance(time, datetime.datetime)
        return time

    @classmethod
    def validate_record(cls, record: Any) -> Any:
        r"""Validate/normalize a record.

        Args:
            record: Record to validate.

        Returns:
            Validated record.

        """
        return record

    @classmethod
    def from_file(cls, fname: str):
        r"""Create a schedule from a JSON file.

        Args:
            fname: Path to the JSON file containing the records.

        Returns:
            New schedule instance containing the records from the file.

        """
        with open(fname, "r") as fd:
            records = json.load(fd)
        return cls(records=records)

    def json(self):
        r"""Get a JSON-serializable representation of the records.

        Returns:
            Mapping between times and lists of records.

        """
        return self.records

    def write_to_file(self, fname: str,
                      overwrite: Optional[bool] = False) -> None:
        r"""Write the records to a JSON file.

        Args:
            fname: Path to the file that the records should be written
                to.
            overwrite: If True, overwrite the file if it already
                exists.

        Raises:
            ValueError: If the file already exists and overwrite is not
                set.

        """
        if (not overwrite) and os.path.isfile(fname):
            raise ValueError(f"File already exists and overwrite not "
                             f"set: {fname}")
        with open(fname, "w") as fd:
            json.dump(self.json(), fd, indent=4)
            fd.write("\n")

    def append_from_file(self, fname: str):
        r"""Append records from a JSON file to this schedule.

        Args:
            fname: Path to the JSON file containing the records.

        """
        with open(fname, "r") as fd:
            records = json.load(fd)
        for k, v in records.items():
            for x in v:
                self.record(k, x)

    def clear(self) -> None:
        r"""Clear the records."""
        self.records.clear()

    def copy(self) -> "BaseSchedule":
        r"""Create a deep copy of this schedule.

        Returns:
            New schedule instance with copied records.

        """
        out = type(self)()
        out.records = copy.deepcopy(self.records)
        return out

    def record(self, time: str | datetime.datetime, record: Any) -> None:
        r"""Add a record.

        Args:
            time: Time record.
            record: Record to add.

        """
        time = self.validate_time(time)
        record = self.validate_record(record)
        self.records[time].append(record)

    def __getitem__(self, time: str | datetime.datetime) -> Any:
        r"""Get the records at a given time.

        Args:
            time: Time to get records for.

        Returns:
            List of records at the provided time.

        """
        time = self.validate_time(time)
        return self.records[time]

    def __setitem__(self, time: str | datetime.datetime,
                    records: List[Any]) -> None:
        r"""Set the records at a given time.

        Args:
            time: Time to set records for.
            records: List of records to set.

        """
        time = self.validate_time(time)
        assert isinstance(records, list)
        records = [
            self.validate_record(x) for x in records
        ]
        self.records[time] = records

    def __delitem__(self, time: str | datetime.datetime) -> None:
        r"""Delete the records at a given time.

        Args:
            time: Time to delete records for.

        """
        time = self.validate_time(time)
        del self.record[time]

    def __iter__(self) -> Iterator[Tuple[datetime.datetime, List[Any]]]:
        r"""Iterate over the times in chronological order.

        Yields:
            Times with associated records.

        """
        for k in sorted(self.records.keys()):
            yield k
            # yield (k, v)

    def __len__(self) -> int:
        r"""Get the number of times in the schedule.

        Returns:
            int: Number of times in the schedule.

        """
        return len(self.records)

    def items_records(
            self, maxtime: Optional[datetime.datetime] = None,
    ) -> Iterator[Tuple[datetime.datetime, Any]]:
        r"""Iterate over individual records.

        Args:
            maxtime: Maximum (inclusive) time to iterate over.

        Yields:
            Tuples of (time, record) pairs.

        """
        for t, records in self.items():
            if maxtime is not None and t > maxtime:
                break
            for record in records:
                yield (t, record)


class ModelOperation(BaseModel):
    r"""Class for storing a single operation to be performed on a model.

    An operation records the method to call (e.g. ``set``, ``act``,
    ``setvars``, ``actvars``), the arguments to pass to that method, and
    whether or not the operation has already been performed.

    """

    method: Literal["set", "act", "setvars", "actvars"] = Field(
        description="Operation method name",
    )
    args: Optional[tuple] = Field(
        default_factory=lambda: tuple(),
        description="Operation arguments",
    )
    kwargs: Optional[dict] = Field(
        default_factory=lambda: {},
        description="Operation keyword arguments",
    )
    complete: Optional[bool] = Field(
        default=False,
        description="True if the operation has been performed",
    )

    @classmethod
    def from_json(cls, data: dict):
        r"""Create a model operation from a JSON-serializable mapping.

        The mapping may either contain an ``action`` key (shorthand for
        constructing an ``act`` operation with the remaining items as
        keyword arguments) or the explicit ``method``, ``args``, and
        ``kwargs`` keys.

        Args:
            data: Mapping describing the operation.

        Returns:
            New model operation instance.

        Raises:
            AssertionError: If the mapping specifies ``method`` but
                also contains unrecognized keys.

        """
        if "action" in data:
            method = "act"
            args = (data.pop("action"), )
            kwargs = data
        else:
            assert "method" in data
            method = data.pop("method")
            args = data.pop("args", tuple())
            kwargs = data.pop("kwargs", {})
            assert not data
        return cls(method=method, args=args, kwargs=kwargs)

    def __str__(self) -> str:
        r"""Get a string representation of the operation.

        Returns:
            String representation.

        """
        return f"ModelOperation({self.method}, {self.args}, {self.kwargs})"

    def json(self) -> dict:
        r"""Get a JSON-serializable representation of the operation.

        Returns:
            Mapping describing the operation.

        """
        return {"method": self.method,
                "args": self.args,
                "kwargs": self.kwargs}


class ModelSchedule(BaseSchedule):
    r"""Class for storing a schedule of model operations.

    Records are :class:`ModelOperation` instances, optionally grouped by
    the time/date at which they should be performed.

    """

    @classmethod
    def validate_record(cls, record: Any) -> Any:
        r"""Validate/normalize a record.

        Records can be provided as an existing
        :class:`ModelOperation` instance, a mapping, or a
        ``(method, args, kwargs)`` tuple.

        Args:
            record: Record to validate.

        Returns:
            Validated record.

        """
        if isinstance(record, ModelOperation):
            return record
        if isinstance(record, Mapping):
            return ModelOperation.from_json(record)
        assert isinstance(record, tuple)
        assert len(record) == 3
        record = {
            k: v for k, v in zip(["method", "args", "kwargs"], record)
        }
        return ModelOperation(**record)

    @property
    def json(self) -> dict:
        r"""dict: JSON-serializable representation of the schedule.

        Maps times to lists of JSON-serializable operations.
        """
        return {
            t: [x.json() for x in records]
            for t, records in self.records.items()
        }

    @property
    def actions(self) -> List[str]:
        r"""list: Sorted list of action names referenced by the
        scheduled operations."""
        out = set()
        for v in itertools.chain(self.cached.values(),
                                 self.records.values()):
            for x in v:
                if v.method == "act":
                    out.add(v.args[0])
                elif v.method == "actvars":
                    out |= set(v.args[0].keys())
        return sorted(list(out))

    def restore_completed(self) -> None:
        r"""Restored the cached records."""
        for k, v in self.records.items():
            for x in v:
                x.complete = False

    def items_records(
            self, maxtime: Optional[datetime.datetime] = None,
            mark_completed: Optional[bool] = False,
    ) -> Iterator[Tuple[datetime.datetime, Any]]:
        r"""Iterate over individual records that are not marked as
        completed.

        Args:
            maxtime: Maximum (inclusive) time to iterate over.
            mark_completed: If true, the yielded records will be marked
                as completed.

        Yields:
            Tuples of (time, record) pairs.

        """
        for t, x in super().items_records(maxtime=maxtime):
            if x.complete:
                continue
            yield t, x
            if mark_completed:
                x.complete = True


class BaseModelEngine(BaseModel, ABC, metaclass=_SimulatorEngineMeta):
    r"""Base class for exposing a model as an environment engine."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    _MODEL_NAME: ClassVar[Optional[str]] = None
    _allow_bulk_set: ClassVar[bool] = False
    _allow_bulk_get: ClassVar[bool] = False
    _allow_bulk_act: ClassVar[bool] = False
    _SIMULATOR_FIELD_ANNOTATIONS: ClassVar[dict] = {}
    INPUT_FILE_TYPE: ClassVar[Any] = None
    AVAILABLE_ACTION_MAP: ClassVar[dict] = {}
    CONTROL_ACTION_MAP: ClassVar[dict] = {
        "resume": {
            "description": (
                "Continue the simulation to the next interaction"
            ),
            "action_param": None,
            "num_levels": -1,
        },
        "stop": {
            "description": "Stop the simulation",
            "action_param": None,
            "num_levels": -1,
        },
        "complete": {
            "description": (
                "Run the simulation to completion without any "
                "additional interactions"
            ),
            "action_param": None,
            "num_levels": -1,
        },
        "restart": {
            "description": "Restart the simulation from the beginning",
            "action_param": None,
            "num_levels": -1,
        },
        "scrub": {
            "description": (
                "Move the simulation forward or backwards in time by "
                "{time} days"
            ),
            "action_param": "time",  # None,
            "num_levels": 0,
            "param_desc": {
                "time": {
                    "type": "number",
                    "default": 10,
                },
            },
        },
        "set": {
            "description": (
                "Set the value of the {name} simulation state variable "
                "to {value}"
            ),
            "action_param": "name",
            "param_desc": {
                "name": {
                    "type": "string",
                    "enum": ["time"]  # TODO: Set this for the simulator
                },
                "value": {
                    "type": "number",
                },
            },
        },
        "get": {
            "description": (
                "Get the value of the {name} simulation state variable"
            ),
            "action_param": "name",
            "param_desc": {
                "name": {
                    "type": "string",
                    "enum": ["time"]  # TODO: Set this for the simulator
                },
            },
        },
    }
    EXPLICIT_PARAM: ClassVar[List[str]] = []
    DATE_PARAM: ClassVar[list] = [("start_time", "end_time", "duration")]
    DEFAULT_PARAM: ClassVar[dict] = {}
    MINIMUM_TIMESTEP: ClassVar[datetime.timedelta] = datetime.timedelta(
        days=0)
    EXAMPLE_KWARGS: ClassVar[dict] = None
    EXAMPLE_STATE: ClassVar[Tuple[str, float]] = ("INVALID", 0.5)
    EXAMPLE_ACTION: ClassVar[Tuple[str, dict]] = ("INVALID", {})
    FORM_FIELD_ORDER: ClassVar[List[str]] = []

    model_file: Optional[str | List[str] | CliSuppress[BaseModelFile]
                         | SkipJsonSchema[None]] = Field(
        default=None,
        description="Path to one or more model input files.")
    model_suffix: Optional[Union[str, SkipJsonSchema[None]]] = Field(
        default=None,
        description="Additional suffix to add to a copy of the provided "
                    "model file to ensure that it is unique.",
        json_schema_extra={"hidden_for_server": True},
    )
    output_dir: Optional[str | SkipJsonSchema[None]] = Field(
        default=None,
        description="Path to the directory where output should be saved.",
        json_schema_extra={"hidden_for_server": True},
    )
    start_time: Optional[
        datetime.datetime | SkipJsonSchema[None]] = SimulatorField(
            default=None,
            examples=[datetime.datetime.fromisoformat("1991-01-01")],
            description="Start time of the simulation (ISO 8601 format)")
    end_time: Optional[
        datetime.datetime | SkipJsonSchema[None]] = SimulatorField(
            default=None,
            examples=[datetime.datetime.fromisoformat("1991-11-05")],
            description="End time of the simulation (ISO 8601 format)")
    duration: Optional[
        datetime.timedelta | SkipJsonSchema[None]] = SimulatorField(
            default=None,
            description="Duration of the simulation. Only used if "
                        "either start_time or end_time is not provided.",
            zero_indicates_null=True,
            hidden_for_server=True,
        )
    timestep: Optional[datetime.timedelta | SkipJsonSchema[None]] = Field(
        default=None,
        examples=[datetime.timedelta(1)],
        description="Time step that should be taken when the "
                    "simulation resumes between pauses for user "
                    "interaction and/or logging output variables "
                    "in the trace",
        json_schema_extra={"zero_indicates_null": True},
    )
    output_vars: Optional[
        List[str] | SkipJsonSchema[None]] = SimulatorField(
            default=None,
            description="List of state variable names to record in the "
                        "trace at each time step.",
            server_default=None,
        )
    param: CliSuppress[Optional[dict | SkipJsonSchema[None]]] = Field(
        default=None,
        description="Model parameters to update at the beginning of the "
                    "simulation.")
    actions: Optional[List[str] | CliSuppress[dict]
                      | CliSuppress[ModelActionSet]
                      | SkipJsonSchema[None]] = Field(
        default=None,
        description="Names or descriptions of the actions available "
                    "when running interactively.")
    action_param: CliSuppress[Optional[dict | SkipJsonSchema[None]]] = Field(
        default=None,
        description="Action parameters to use keyed to action names.")
    operation_schedule_file: Optional[str | SkipJsonSchema[None]] = Field(
        default=None,
        description="Path to file containing a set of actions to perform")
    operation_schedule: CliSuppress[
        Optional[MutableMapping[datetime.datetime, tuple]]] = Field(
            default_factory=ModelSchedule,
            description="Schedule of actions to perform.",
        )
    model_log_level: CliSuppress[
        Optional[str | int | SkipJsonSchema[None]]] = Field(
            default=logging.INFO,
            description="Level at which stdout from the model should "
                        "be logged",
            json_schema_extra={"hidden_for_server": True},
        )
    non_interactive: CliSuppress[
        Optional[bool | SkipJsonSchema[None]]] = Field(
            default=False,
            description="If true, don't run the model interactively",
            json_schema_extra={"hidden_for_server": True},
        )
    overwrite: Optional[bool | SkipJsonSchema[None]] = Field(
        default=False,
        description="Overwrite existing model output if it already exists",
        json_schema_extra={"hidden_for_server": True},
    )

    def model_post_init(self, __context: Any) -> None:
        r"""Initialize the model engine."""
        self.products = []
        self.initial_param = (self.param.copy()
                              if self.param is not None else {})
        self.initial_param_static = {}
        self.initial_param_dynamic = {}
        self.initial_param_src = {}
        self.history = ModelSchedule()
        self.trace = defaultdict(lambda: [])
        self.model = None
        self.tzinfo = None
        for t in [self.start_time, self.end_time]:
            if isinstance(t, datetime.datetime) and t.tzinfo:
                self.tzinfo = t.tzinfo
                break
        if isinstance(self.model_file, BaseModelFile):
            self.model = self.model_file
            self.model_file = self.model.fname
        elif self.model_file:
            if ((self.model_dir()
                 and (not os.path.isfile(self.model_file))
                 and (not os.path.isabs(self.model_file))
                 and os.path.isfile(
                     os.path.join(self.model_dir(), self.model_file)))):
                self.model_file = os.path.join(
                    self.model_dir(), self.model_file)
            if os.path.isfile(self.model_file):
                self.model = self.INPUT_FILE_TYPE(self.model_file)
        if not isinstance(self.operation_schedule, ModelSchedule):
            self.operation_schedule = ModelSchedule(
                records=self.operation_schedule)
        if self.non_interactive:
            self.actions = []
            self.action_param = {}
            if self.operation_schedule_file or self.operation_schedule:
                logger.warning(
                    "Predefined action schedule not supported for "
                    "non-interactive models"
                )
                self.operation_schedule_file = None
                self.operation_schedule.clear()
        if self.operation_schedule_file:
            self.operation_schedule.append_from_file(
                self.operation_schedule_file)
        # TODO: Update default actions based on those in the
        #   operation_schedule
        # if self.operation_schedule:
        #     self.operation_schedule.actions
        self.actions = self._check_actions(self.actions)
        if self.action_param:
            for k, v in self.action_param.items():
                self.actions.set_param(v, action=k)
        if self.model is None:
            self.model = self.create_model_file()
            if self.model_file is None:
                self.model_file = self.model.fname
        self.update_model_file()
        if not self.is_installed():
            self.install()

    @field_validator('start_time', 'end_time', mode="before")
    @classmethod
    def check_datetime(cls, v):
        r"""Parse datetime strings in ISO 8601 format."""
        if isinstance(v, str):
            return datetime.datetime.fromisoformat(v)
        return v

    @field_validator('actions', mode="before")
    @classmethod
    def check_actions(cls, v):
        r"""Parse actions input."""
        return cls._check_actions(v)

    @field_validator('operation_schedule', mode="before")
    @classmethod
    def check_operation_schedule(cls, v):
        r"""Parse action schedule."""
        if isinstance(v, ModelSchedule):
            return v
        return ModelSchedule(records=v)

    @classmethod
    def _check_actions(cls, v, **kwargs):
        r"""Check actions."""
        if isinstance(v, ModelActionSet):
            if not kwargs:
                return v
        elif v is None:
            v = cls.AVAILABLE_ACTION_MAP.copy()
        elif isinstance(v, list):
            vdict = {}
            for k in v:
                if isinstance(k, str):
                    vdict[k] = (
                        cls.AVAILABLE_ACTION_MAP[k].copy()
                        if k in cls.AVAILABLE_ACTION_MAP
                        else dict(cls.CONTROL_ACTION_MAP[k].copy(),
                                  is_control=True)
                    )
                elif isinstance(k, ModelAction):
                    vdict[k.name] = k
                elif isinstance(k, dict):
                    vdict[k["name"]] = k
            v = vdict
        assert isinstance(v, (dict, ModelActionSet))
        return ModelActionSet.create(v, **kwargs)

    @field_validator('duration', 'timestep', mode="before")
    @classmethod
    def check_timedelta(cls, v):
        r"""Parse timedelta in days."""
        if isinstance(v, (int, float)):
            v = datetime.timedelta(days=v)
        if isinstance(v, datetime.timedelta) and v <= cls.MINIMUM_TIMESTEP:
            return None
        return v

    @field_validator('actions', 'output_vars', mode="before")
    @classmethod
    def check_list(cls, v):
        r"""Parse comma separated list."""
        if isinstance(v, str):
            return [vv.strip() for vv in v.split(",")]
        return v

    @classmethod
    def parameter_fields(cls) -> list:
        r"""Get the model fields that are also simulator parameters."""
        return [k for k in cls.model_fields.keys()
                if cls.get_field_metadata(k, None) is not None]

    @classmethod
    def get_field_metadata(cls, k: str,
                           default: Optional[Any] = NoDefault) -> dict:
        r"""Get simulator field metadata.

        Args:
            k: Field name.
            default: Default to return if the field does not exist or
                does not have metadata.

        Returns:
            dict: Metadata.

        Raises:
            KeyError: If the field does not exist or does not have
                metadata and a default is not provided.

        """
        if ((k not in cls.model_fields
             or not hasattr(cls.model_fields[k], "simulator_metadata"))):
            if default is NoDefault:
                raise KeyError(k)
            return default
        return cls.model_fields[k].simulator_metadata

    @classmethod
    def data_dir(cls) -> str:
        r"""Get the directory containing model data.

        Returns:
            str: The directory containing model data.

        """
        from .utils import cfg
        out = cfg["directories"].get(f'{cls._MODEL_NAME}_data', None)
        if out is None:
            out = os.path.join(cfg["directories"]["source"],
                               f'{cls._MODEL_NAME}_data')
        return out

    @classmethod
    def model_dir(cls) -> str:
        r"""Get the directory containing the model.

        Returns:
            str: The directory containing the model.

        """
        from .utils import cfg
        out = cfg["directories"].get(cls._MODEL_NAME, None)
        if out is None:
            out = os.path.join(cfg["directories"]["models"],
                               cls._MODEL_NAME)
        return out

    @classmethod
    def is_installed(cls) -> bool:
        r"""Check if the model is installed in the specified directory.

        Returns:
            bool: True if the model is installed, False otherwise.

        """
        model_dir = cls.model_dir()
        return isinstance(model_dir, str) and os.path.isdir(model_dir)

    @classmethod
    def download(cls, model_dir: Optional[str] = None,
                 **kwargs: Any) -> None:
        r"""Clone the simulator from a git repository.

        Args:
            model_dir: Path to the root directory where the model should
                be downloaded. Defaults to the auto-detected directory.
            \*\*kwargs: Additional keyword arguments are passed to
                utils.partialclone for .git URLs.

        """
        url = cfg[cls._MODEL_NAME]["url"]
        if url.endswith(".git"):
            if model_dir is None:
                model_dir = cls.model_dir()
            if "commit" in cfg[cls._MODEL_NAME]:
                kwargs.setdefault("commit", cfg[cls._MODEL_NAME]["commit"])
            utils.partialclone(url, model_dir, **kwargs)
            return
        raise NotImplementedError("Only download via git clone is "
                                  "currently supported")

    @classmethod
    def install(cls, always_yes: bool = False,
                force: bool = False) -> None:
        r"""Install the model if it is not installed.

        Args:
            always_yes: If True, don't ask the user for approval.
            force: Force reinstallation of the simulator even if it is
                already installed.

        """
        from .utils import cfg
        model_dir = cls.model_dir()
        reinstall = (cls.is_installed() and force)
        if cls.is_installed() and not force:
            if model_dir != cfg["directories"].get(cls._MODEL_NAME, None):
                cfg.set("directories", cls._MODEL_NAME, model_dir)
                cfg.write()
            logger.info(f"{cls._MODEL_NAME} already installed in "
                        f"{model_dir}")
            return
        prefix = ""
        if ((cfg["directories"].get(cls._MODEL_NAME, None) is not None
             and not reinstall)):
            prefix = (
                f"The {cls._MODEL_NAME} model is not installed in the "
                f"specified directory. "
            )
        if always_yes:
            ans = True
        else:
            ans = promptuser_boolean(
                f"{prefix}Install the {cls._MODEL_NAME} model into "
                f"\"{model_dir}\"?",
                _gha_default=True)
        if not ans:
            raise RuntimeError(
                f"{cls._MODEL_NAME} model required to proceed")
        cls.download(model_dir)
        cls._install(model_dir)
        cfg.set("directories", cls._MODEL_NAME, model_dir)
        if not cls.is_installed():
            raise RuntimeError(
                f"{cls._MODEL_NAME} model installation failed")
        cfg.write()
        return

    @classmethod
    @abstractmethod
    def _install(cls, model_dir: str) -> None:
        r"""Install the model.

        Args:
            model_dir: Path to the directory where the model should
                be installed.

        """
        raise NotImplementedError  # pragma: no cover

    @property
    def output_file(self) -> str:
        r"""str: Path to a file containing the simulation results."""
        return None

    def get_results(self) -> Any:
        r"""Get the simulation results."""
        return None

    def get_trace(self) -> Dict[str, list]:
        r"""Get the recorded trace as a dictionary of lists (instead
        of a dictionary mapping from time to parameters)"""
        out = {}
        for k, v in self.trace.items():
            if not out:
                out["time"] = []
                out.update({kk: [] for kk in v.keys()})
            out["time"].append(k)
            for kk, vv in v.items():
                out[kk].append(vv)
        return out

    def has_param(self, name: str,
                  skip_file: Optional[bool] = False) -> bool:
        r"""Check if a model has a parameter value set.

        Args:
            name: Name of parameter to check.
            skip_file: If True, don't try to read the parameter from the
                file.

        Returns:
            bool: True if the parameter is set, False otherwise.

        """
        try:
            self.get_param(name, skip_file=skip_file)
            return True
        except KeyError:
            return False

    def del_param(self, name: str, src: Optional[List[str]] = None) -> bool:
        r"""Clear a model parameter.

        Args:
            name: Name of parameter to clear.
            src: If provided, only delete the parameter if the source is
                 one of the listed values.

        """
        if src and not self.initial_param_src.get(name, "").startswith(src):
            return
        self.initial_param.pop(name, None)
        self.initial_param_src.pop(name, None)
        self.initial_param_static.pop(name, None)
        self.initial_param_dynamic.pop(name, None)
        if name in self.EXPLICIT_PARAM:
            setattr(self, name, None)

    def set_param(self, name: str, value: Any,
                  src: Optional[str] = "USER",
                  dont_update: Optional[bool] = False) -> bool:
        r"""Set a model parameter, updating the value for actions where
        appropriate.

        Args:
            name: Name of parameter to set.
            value: Parameter value.
            src: Description of where the parameter came from.
            dont_update: If True, don't update the model file.

        Returns:
            bool: True if the set was successful.

        """
        if self.is_running:
            raise KeyError(f"Cannot update initial parameter \"{name}\" "
                           f"after the model is running")
        self.initial_param[name] = value
        if name in self.EXPLICIT_PARAM:
            setattr(self, name, value)
        self.initial_param_src[name] = src
        if self.initial_param_static.get(name, None) != value:
            self.initial_param_static.pop(name, None)
        if self.initial_param_dynamic.get(name, None) != value:
            self.initial_param_dynamic.pop(name, None)
        other_values = {}
        names_update = [name]
        if name not in self.initial_param_static:
            if name == "year":
                for k1, k2, kdiff in self.DATE_PARAM:
                    v1 = self.get_param(k1, None, skip_file=True)
                    v2 = self.get_param(k2, None, skip_file=True)
                    if v1 is not None and v2 is not None:
                        vdiff = v2 - v1
                    else:
                        vdiff = self.get_param(kdiff, None,
                                               skip_file=True)
                    if v1 is not None:
                        other_values[k1] = (v1, v1.replace(year=value))
                        if vdiff is not None:
                            other_values[k2] = (
                                v2, other_values[k1][1] + vdiff)
                    elif v2 is not None:
                        other_values[k2] = (v2, v2.replace(year=value))
                        if vdiff is not None:
                            other_values[k1] = (
                                v1, other_values[k2][1] - vdiff)
            else:
                for x in self.DATE_PARAM:
                    if name not in x:
                        continue
                    for k in list(x) + ["year"]:
                        if k == name:
                            continue
                        if self.initial_param_src.get(
                                k, "").startswith("CALC"):
                            v = self.get_param(k, None, skip_file=True)
                            other_values[k] = (
                                v,
                                self.calc_param(k, None, skip_file=True)
                            )
        for k, (v, vnew) in other_values.items():
            if vnew is None or v == vnew:
                continue
            self.set_param(
                k, vnew,
                src=f"{self.initial_param_src[k]}-{name}",
                dont_update=True,
            )
            names_update.append(k)
        if dont_update:
            return True
        return self.update_param_in_file(names_update)

    def get_param(self, name: str, default: Optional[Any] = NoDefault,
                  skip_file: Optional[bool] = False,
                  skip_calc: Optional[bool] = False,
                  skip_default: Optional[bool] = False,
                  skip_src: Optional[List[str]] = None) -> Any:
        r"""Get a model parameter.

        Args:
            name: Name of parameter to get.
            default: Default to return if the parameter cannot be
                located.
            skip_file: If True, don't try to read the parameter from the
                file.
            skip_calc: If True, don't try to calculate missing parameters.
            skip_default: If True, don't use values in DEFAULT_PARAM for
                missing parameters.
            skip_src: Set of sources that should be ignored.

        Returns:
            Parameter value.

        Raises:
            KeyError: If a parameter value cannot be located and default
                is not provided.

        """
        if skip_src:
            if self.initial_param_src.get(name, "").startswith(skip_src):
                if default is not NoDefault:
                    return default
                raise KeyError(name)
            if "CALC" in skip_src:
                skip_calc = True
            if "FILE" in skip_src:
                skip_file = True
            if "DEFAULT" in skip_src:
                skip_default = True
        if name in self.EXPLICIT_PARAM:
            v = getattr(self, name, None)
            if v is not None:
                self.initial_param_src.setdefault(name, "ATTR")
                if ((name in self.initial_param
                     and self.initial_param[name] != v)):
                    logger.warning(
                        f"Parameter \"{name}\" specified as both an "
                        f"explicit keyword argument to {type(self)} "
                        f"and in \"param\". The keyword argument "
                        f"{v} will be used and the param value "
                        f"{self.initial_param[name]} will be discarded."
                    )
                return v
        if name in self.initial_param:
            self.initial_param_src.setdefault(name, "INIT")
            return self.initial_param[name]
        if not skip_calc:
            try:
                out = self.calc_param(name, skip_file=skip_file)
                self.initial_param_src[name] = "CALC"
                return out
            except KeyError:
                pass
        if (not skip_default) and name in self.DEFAULT_PARAM:
            out = self.DEFAULT_PARAM[name]
            self.initial_param_src[name] = "DEFAULT"
            return out
        if not skip_file:
            try:
                out = self.model.get(name)
                self.initial_param_src[name] = "FILE"
                return out
            except KeyError:
                pass
        if default is not NoDefault:
            return default
        raise KeyError(name)

    def calc_param(self, name: str, default: Optional[Any] = NoDefault,
                   **kwargs: Any) -> Any:
        r"""Calculate a parameter from other parameters.

        Args:
            name: Parameter to calculate.
            default: Default to return if the parameter cannot be
                calculated.
            **kwargs: Additional keyword arguments are passed to
                get_param when getting parameters used in the
                calculation.

        Returns:
            Calculated parameter value.

        """
        # Prevent infinite recursion
        kws = dict(kwargs, skip_calc=True)
        for k1, k2, kdiff in self.DATE_PARAM:
            if name not in [k1, k2, kdiff]:
                continue
            try:
                if name == k1:
                    v2 = self.get_param(k2, **kws)
                    vdiff = self.get_param(kdiff, **kws)
                    out = v2 - vdiff
                elif name == k2:
                    v1 = self.get_param(k1, **kws)
                    vdiff = self.get_param(kdiff, **kws)
                    out = v1 + vdiff
                elif name == kdiff:
                    v1 = self.get_param(k1, **kws)
                    v2 = self.get_param(k2, **kws)
                    out = v2 - v1
                return out
            except KeyError:
                pass
        if default is not NoDefault:
            return default
        raise KeyError(name)

    def update_param_in_file(
            self, names: Optional[List[str]] = None,
            required: Optional[bool] = False,
    ) -> bool:
        r"""Update a parameter in the model file if it has changed.

        Args:
            names: Names of parameters to set. If not provided, all
                parameters that have been updated since the last time
                update_param_in_file was called will be set.
            required: If True, a KeyError will be raised if a value
                cannot be updated for any of the specified names.

        Returns:
            bool: True if the update was successful.

        """
        if names is None:
            names = list(self.initial_param.keys())
        if self.is_running:
            raise KeyError(f"Cannot update initial parameters "
                           f"\"{names}\" after the model is running")
        missing = []
        added = {}
        for k in names:
            if k not in self.initial_param:
                missing.append(k)
                continue
            elif k in self.initial_param_static:
                continue
            elif k in self.initial_param_dynamic:
                missing.append(k)
                continue
            value = self.initial_param[k]
            added[k] = value
            try:
                if self.initial_param_src[k] != "FILE":
                    self.model.set(k, value)
                self.initial_param_static[k] = value
            except KeyError:
                self.initial_param_dynamic[k] = value
                missing.append(k)
        if added:
            self.actions.set_param(added, src="model parameters")
            logger.info(f"Synchronized parameters:\n"
                        f"{pprint.pformat(added)}")
        if required and missing:
            raise KeyError(f"Failed to update parameters: "
                           f"{missing}")
        logger.info(
            f"initial_param:\n{pprint.pformat(self.initial_param)}")

    def sync_param(self, names: Optional[List[str]] = None,
                   required: Optional[bool] = False,
                   dont_update: Optional[bool] = False,
                   skip_file: Optional[bool] = False,
                   **kwargs: Any) -> None:
        r"""Set/get explicit model file parameters.

        Args:
            names: Names of parameters to synchronize.
            required: If True, a KeyError will be raised if a value
                cannot be found for any of the specified names.
            dont_update: If True, don't update the model file.
            skip_file: If True, only sync parameters between initial_param
                and field attributes, but do not inspect the file.
            **kwargs: Additional keyword arguments are passed to
                get_param for each name.

        Raises:
            KeyError: If required is True and a value cannot be found
                for any of the specified names.

        """
        if names is None:
            names = list(self.initial_param.keys())
            if not skip_file:
                names = list(set(names) | set(self.EXPLICIT_PARAM))
        elif isinstance(names, str):
            names = [names]
        for k in names:
            try:
                v = self.get_param(k, skip_file=skip_file, **kwargs)
            except KeyError:
                continue
            self.set_param(k, v, src=self.initial_param_src[k],
                           dont_update=True)
        if not dont_update:
            self.update_param_in_file(names, required=required)

    def create_model_file(self, **kwargs) -> BaseModelFile:
        r"""Create the model input file.

        Args:
            \*\*kwargs: Keyword arguments are passed to INPUT_FILE_TYPE
                create_from_parameters method.

        Returns:
            BaseModelFile: Constructed model input file.

        """
        kwargs.setdefault('dst', self.model_file)
        kwargs.setdefault('directory', self.output_dir)
        kwargs.setdefault('interactive', (not self.non_interactive))
        kwargs.setdefault('actions', list(self.actions.keys()))
        for k in self.parameter_fields():
            if k in kwargs:
                continue
            v = getattr(self, k, None)
            if v is not None:
                kwargs[k] = v
        return self.INPUT_FILE_TYPE.create_from_parameters(**kwargs)

    def update_model_file(self) -> None:
        r"""Update the model file to make it interactive and set the
        start/end times."""
        if self.non_interactive:
            assert not self.model.is_interactive
        elif not self.model.is_interactive:
            self.model.make_interactive(list(self.actions.keys()))
        if self.output_dir or self.model_suffix:
            self.model.move(directory=self.output_dir,
                            suffix=self.model_suffix)
        self.sync_param()
        for k1, k2, kdiff in self.DATE_PARAM:
            v1 = getattr(self, k1, None)
            v2 = getattr(self, k2, None)
            if v1 is not None and v2 is not None and v1 >= v2:
                raise ValueError(f"{k2} ({v2}) does "
                                 f"not come after {k1} "
                                 f"({v1})")
        if not self.model.exists:
            self.model.write()

    @classmethod
    def default_server_fields(cls) -> dict:
        r"""dict: The default fields that should be used for a server
        that are not simulator fields."""
        return {
            "actions": list(cls.AVAILABLE_ACTION_MAP.keys()),
            "model_file": None,
        }

    @classmethod
    def select_actions(cls, actions: Optional[List[str]] = None,
                       action_map: Optional[dict] = None) -> dict:
        r"""Select a set of default actions.

        Args:
            actions: Set of actions to select.
            action_map: Map that actions should be selected from.

        Returns:
            dict: Description of selected actions.

        """
        action_map = action_map or {}
        if actions is None:
            actions = (list(action_map.keys())
                       or list(cls.AVAILABLE_ACTION_MAP.keys()))
        return {
            k: action_map.get(
                k, (
                    cls.AVAILABLE_ACTION_MAP[k].copy()
                    if k in cls.AVAILABLE_ACTION_MAP
                    else dict(cls.CONTROL_ACTION_MAP[k].copy(),
                              is_control=True)
                )
            )
            for k in actions
        }

    @property
    def is_complete(self) -> bool:
        r"""bool: True if the simulation is complete."""
        if self.current_time is None or self.end_time is None:
            return False
        return self.current_time >= self.end_time

    def __del__(self) -> None:
        r"""Stop the model engine and cleanup the model file."""
        self.stop(cleanup=True)

    @property
    @abstractmethod
    def is_running(self) -> bool:
        r"""bool: True if the model engine is still running."""
        raise NotImplementedError  # pragma: no cover

    @property
    def is_operable(self) -> bool:
        r"""bool: True if the model engine is running and functioning."""
        return self.is_running

    @property
    @abstractmethod
    def current_time(self) -> datetime.datetime:
        r"""datetime.datetime: Current simulation time."""
        raise NotImplementedError  # pragma: no cover

    def parse_time(self, time: Any) -> datetime.datetime:
        r"""Parse time information."""
        if isinstance(time, (int, float)):
            time = datetime.timedelta(days=time)
        elif isinstance(time, str):
            time = datetime.datetime.fromisoformat(time)
        return self.add_tzinfo(time)

    def add_tzinfo(self, time: datetime.datetime) -> datetime.datetime:
        r"""Add simulation timezone information to a naive time."""
        if not isinstance(time, datetime.datetime):
            return time
        if self.tzinfo:
            if time.tzinfo:
                out = time.astimezone(self.tzinfo)
            else:
                out = self.tzinfo.localize(time)
            return out
        return time.replace(tzinfo=self.tzinfo)

    @classmethod
    def create_and_run(cls, timestep: Optional[int] = 0,
                       plot: Optional[Any] = False,
                       **kwargs: Any) -> str:
        r"""Create and run a simulation using this simulator.

        Args:
            timestep: Time between interactive actions (in days).
                0 for a non-interactive continuous simulation.
            plot: If True or string, the simulation results will be
                plot. If a string is provided, the plot will be saved
                to the specified path. If a matplotlib axes object is
                provided, the simulation results will be added to the
                axes.
            **kwargs: Additional keyword arguments are passed to the
                class constructor.

        Returns:
            str: The path to the simulator output.

        """
        existing = False
        if timestep == 0:
            kwargs.setdefault("non_interactive", True)
            engine = cls(**kwargs)
            if ((engine.output_file
                 and os.path.isfile(engine.output_file)
                 and not engine.overwrite)):
                logger.info(f"Output already exists: {engine.output_file}")
                existing = True
            else:
                engine.run()
            out = engine.output_file
        else:
            from . import get_simulator_class
            kwargs["intervention_interval"] = timestep
            env_cls = get_simulator_class(cls._MODEL_NAME, "env")
            env = env_cls.create_interactive_for_human(**kwargs)
            if env.model.output_file and os.path.isfile(env.model.output_file):
                logger.info(f"Output already exists: {env.model.output_file}")
                existing = True
            else:
                try:
                    # Stop at each timestep to ask the user what action
                    # to take using a prompt generated from the current
                    # observation
                    logger.info(
                        "Simulation will pause at each timestep to ask "
                        "the user for an action")
                    env.run_interactive_for_human()
                finally:
                    env.close()
            engine = env.model
            out = env.model.output_file
        if not existing:
            logger.info(f"Output written to {out}")
        if not plot:
            return out
        figure, axes = cls._setup_plot(plot)
        engine.plot_output(axes)
        cls._finalize_plot(plot, figure, axes)
        return out

    def plot_output(self, axes):
        r"""Plot the output from a simulation run.

        Args:
            axes: Matplotlib axes that the data should be plot on.

        """
        raise NotImplementedError  # pragma: no cover

    @classmethod
    def _setup_plot(cls, plot: Any):
        r"""Set up plot."""
        figure = None
        axes = False
        if not plot:
            return figure, axes
        import matplotlib.pyplot as plt
        from matplotlib.axes import Axes
        if isinstance(plot, Axes):
            axes = plot
        else:
            figure, axes = plt.subplots()
            axes.set_xlabel("Time")
        return figure, axes

    @classmethod
    def _finalize_plot(cls, plot: Any, figure: Any, axes: Any,
                       legend: Optional[bool] = False):
        r"""Finalize plot."""
        if not plot:
            return
        if isinstance(plot, str):
            if legend:
                axes.legend(loc="upper left")
            figure.savefig(plot)
        elif plot is True:
            import matplotlib.pyplot as plt
            if legend:
                axes.legend(loc="upper left")
            plt.show()

    def run(self, remove_output: bool = False) -> Any:
        r"""Run the model to completion. Recording results.

        Args:
            remove_output: If True, the output files for the model will
                be removed.

        Returns:
            dict: The trace for the model.

        """
        self.start()
        out = None
        if self.non_interactive:
            try:
                while self.is_running:
                    time.sleep(0.1)
            finally:
                self.stop()
                self.cleanup(remove_output=remove_output)
            if not self.is_complete:
                raise ModelEngineError("Model did not complete")
            return out
        try:
            self.fast_forward()
            out = self.get_trace()
        finally:
            self.stop()
            self.cleanup(remove_output=remove_output)
        return out

    def start(self, reset: Optional[bool] = False) -> None:
        r"""Start the model engine.

        Args:
            reset: True if start was called as part of a reset.

        """
        if self.is_running:
            logger.info("Simulation already running...")
            return
        if (((not reset) and self.output_file
             and os.path.isfile(self.output_file))):
            if not self.overwrite:
                logger.warning(
                    f"Output already exists: {self.output_file} and "
                    f"overwrite not set")
                return
            for x in self.products:
                if os.path.isfile(x):
                    os.remove(x)
        self._start()
        if self.non_interactive:
            if self.initial_param_dynamic:
                logger.warning(
                    f"Cannot set parameters directly for a non-interactive "
                    f"run. The following will be discarded: "
                    f"{self.initial_param_dynamic}"
                )
        else:
            self.setvars(self.initial_param_dynamic)
            self.perform_scheduled_operations()
        logger.info(f"Simulating from {self.start_time} to {self.end_time}")
        # added = {}
        # for k in self.EXPLICIT_PARAM:
        #     v = getattr(self, k, None)
        #     if v is not None:
        #         continue
        #     setattr(self, k, self.get(k, allow_error=True))
        #     if getattr(self, k) is not None:
        #         added[k] = getattr(self, k)
        # if added:
        #     logger.info(f"Updated attributes from running model:\n"
        #                 f"{pprint.pformat(added)}")

    @abstractmethod
    def _start(self):
        r"""Start the model engine."""
        raise NotImplementedError  # pragma: no cover

    def stop(self, cleanup: Optional[bool] = False,
             remove_output: Optional[bool] = False) -> None:
        r"""Stop the model engine.

        Args:
            cleanup: If True, cleanup the generated model file.
            remove_output: If True, the output files for the model will
                be removed. Only used if cleanup is True.

        """
        logger.info("Stop called")
        try:
            self._stop()
        finally:
            if cleanup and self.model is not None:
                self.cleanup(remove_output=remove_output)
            if remove_output:
                self.cleanup_output()

    def cleanup(self, remove_output: Optional[bool] = False) -> None:
        r"""Cleanup the model.

        Args:
            remove_output: If True, the output files for the model will
                be removed.

        """
        self.model.cleanup()
        if remove_output:
            self.cleanup_output()

    def cleanup_output(self) -> None:
        r"""Cleanup model output."""
        for x in self.products:
            if os.path.isfile(x):
                os.remove(x)

    @abstractmethod
    def _stop(self):
        r"""Stop the model engine."""
        raise NotImplementedError  # pragma: no cover

    def reset(self) -> None:
        r"""Re-start the model."""
        self.stop()
        self.start(reset=True)
        self.history = ModelSchedule()
        self.trace = defaultdict(lambda: [])
        self.operation_schedule.restore_completed()

    @abstractmethod
    def _get(self, name: str | List[str]) -> Any:
        r"""Send a request to get the current value of simulation state
        variable(s).

        Args:
            name: Name(s) of variable(s) to get the value of.

        Returns:
            object: Current variable value.

        """
        raise NotImplementedError  # pragma: no cover

    @abstractmethod
    def _set(self, name: str | dict, value: Any = None) -> None:
        r"""Send a request to set simulation state variable(s).

        Args:
            name: Name of the variable to update.
            value: New value for the named variable.

        """
        raise NotImplementedError  # pragma: no cover

    @abstractmethod
    def _act(self, action: str | dict, param: dict = None) -> None:
        r"""Perform an action.

        Args:
            name: Name of the action to perform.
            param: Action parameters.

        """
        raise NotImplementedError  # pragma: no cover

    def check_interactive(self):
        r"""Raise a recoverable error if the model is not interactive."""
        if self.non_interactive:
            raise RecoverableError("Model is not interactive")

    @contextlib.contextmanager
    def stop_on_error(self, record: Optional[ModelOperation] = None,
                      allow_error: Optional[bool] = False) -> Iterator[None]:
        r"""Context manager that stops the simulation on an error.

        Args:
            record: Action to log when successful.
            allow_error: If True, a RecoverableError error will not
                result in the simulation being stopped.

        """
        try:
            yield
            if record is not None:
                self.history.record(self.current_time, record)
        except RecoverableError as e:
            if allow_error:
                logger.warning(e)
            else:
                raise
        except BaseException:
            self.stop()
            raise

    def perform_operation(self, op: ModelOperation, **kwargs: Any) -> None:
        r"""Perform an operation.

        Args:
            op: Operation description.

        """
        getattr(self, op.method)(*op.args, **op.kwargs, **kwargs)

    def get(self, name: str, allow_error: Optional[bool] = False) -> Any:
        r"""Send a request to get the current value of a simulation state
        variable.

        Args:
            name: Name of variable to get the value of.
            allow_error: If True, a RecoverableError error will not
                result in the simulation being stopped.

        Returns:
            object: Current variable value.

        """
        out = None
        with self.stop_on_error(allow_error=allow_error):
            self.check_interactive()
            out = self._get(name)
        logger.debug(f"get: {name} -> {out}")
        return out

    def set(self, name: str, value: Any,
            allow_error: Optional[bool] = False,
            dont_record: Optional[bool] = False) -> Any:
        r"""Send a request to set a simulation state variable.

        Args:
            name: Name of the variable to update.
            value: New value for the named variable.
            allow_error: If True, a RecoverableError error will not
                result in the simulation being stopped.
            dont_record: If True, don't add a record of this operation
                to the history.

        """
        out = None
        record = (
            None if dont_record
            else ModelOperation(method="set", args=(name, value, ))
        )
        with self.stop_on_error(allow_error=allow_error, record=record):
            self.check_interactive()
            out = self._set(name, value)
        logger.debug(f"set: {name} -> {value}")
        return out

    def act(self, action: str, *args: Any,
            allow_error: Optional[bool] = False,
            dont_record: Optional[bool] = False,
            **kwargs: Any) -> Any:
        r"""Perform an action.

        Args:
            name: Name of the action to perform.
            *args: Additional positional arguments provide action
                 parameters in the order specified by \"param\" in
                 actions.
            allow_error: If True, a RecoverableError error will not
                result in the simulation being stopped.
            dont_record: If True, don't add a record of this operation
                to the history.
            **kwargs: Additional keyword arguments provide action
                 parameters by name.

        """
        out = None
        record = (
            None if dont_record
            else ModelOperation(method="act", args=(action, *args),
                                kwargs=kwargs)
        )
        with self.stop_on_error(allow_error=allow_error, record=record):
            self.check_interactive()
            if action not in self.actions:
                raise InvalidActionError(
                    f"Unsupported action \"{action}\". Supported "
                    f"actions include: {list(self.actions.keys())}")
            kws = self.actions[action].combine_args_and_kwargs(
                args, kwargs)
            if self.actions[action].is_control:
                out = self._control(action, kws)
            else:
                out = self._act(action, kws)
        logger.debug(f"act: {action}[{args}, {kwargs}]")
        return out

    def _control(self, action: str, param: dict) -> Any:
        r"""Perform a control action.

        Args:
            name: Name of the control action to perform.
            param: Action parameters.

        """
        if action == "set":
            return self.set(param["name"], param["value"])
        elif action == "get":
            return self.get(param["name"])
        elif action == "resume":
            return self.resume()
        elif action == "stop":
            return self.stop()
        elif action == "complete":
            return self.fast_forward()
        elif action == "restart":
            return self.rewind()
        elif action == "scrub":
            return self.scrub(param["time"])
        raise NotImplementedError(f"Control action \"{action}\"")

    def getvars(self, names: list,
                allow_error: Optional[bool] = False) -> dict:
        r"""Send a request to get the current value of a set of
        simulation state variables.

        Args:
            names: Names of variables to get values for.
            allow_error: If True, a RecoverableError error will not
                result in the simulation being stopped.

        Returns:
            dict: Mapping between state variable names and retrieved
                values.

        """
        if self._allow_bulk_get:
            if not names:
                return {}
            with self.stop_on_error(allow_error=allow_error):
                self.check_interactive()
                out = self._get(names)
            logger.debug(f"getvars: {names}")
            return out
        out = {}
        for name in names:
            out[name] = self.get(name, allow_error=allow_error)
        return out

    def setvars(self, values: dict,
                allow_error: Optional[bool] = False,
                dont_record: Optional[bool] = False) -> None:
        r"""Send a request to set simulation state variables.

        Args:
            values: Mapping between state variable names and the
                values they should be set to.
            allow_error: If True, a RecoverableError error will not
                result in the simulation being stopped.
            dont_record: If True, don't add a record of this operation
                to the history.

        """
        if self._allow_bulk_set:
            if not values:
                return
            record = (
                None if dont_record
                else ModelOperation(method="setvars", args=(values, ))
            )
            with self.stop_on_error(allow_error=allow_error,
                                    record=record):
                self.check_interactive()
                self._set(values)
            logger.debug(f"setvars: {values}")
            return
        for k, v in values.items():
            self.set(k, v, allow_error=allow_error,
                     dont_record=dont_record)

    def actvars(self, values: dict,
                allow_error: Optional[bool] = False,
                dont_record: Optional[bool] = False) -> None:
        r"""Perform multiple actions.

        Args:
            values: Mapping between action names and tuples of
                action parameters.
            allow_error: If True, a RecoverableError error will not
                result in the simulation being stopped.
            dont_record: If True, don't add a record of this operation
                to the history.

        """
        if self._allow_bulk_act:
            if not values:
                return
            record = (
                None if dont_record
                else ModelOperation(method="actvars", args=(values, ))
            )
            with self.stop_on_error(allow_error=allow_error,
                                    record=record):
                self.check_interactive()
                missing = [action for action in values.keys()
                           if action not in self.actions]
                if missing:
                    raise InvalidActionError(
                        f"Unsupported action(s) {missing}. Supported "
                        f"actions include: {list(self.actions.keys())}")
                control = [action for action in values.keys()
                           if self.actions[action].is_control]
                if control:
                    raise InvalidActionError(
                        f"Cannot bundle control actions: {control}")
                self._act(values)
            logger.debug(f"actvars: {values}")
            return
        for k, v in values.items():
            self.act(k, *v, allow_error=allow_error,
                     dont_record=dont_record)

    def record_trace(self):
        r"""Record output variables for the current state."""
        if not self.output_vars:
            return {}
        logger.debug(f"Recording trace for t = {self.current_time}...")
        self.trace[self.current_time] = self.getvars(self.output_vars)
        return self.trace[self.current_time]

    def scrub(
            self, time: Union[datetime.datetime,
                              datetime.timedelta,
                              int, float, str]
    ) -> None:
        r"""Fast forwrad or rewind the simulation to the desired time.

        Args:
            time: Time that simulation should be run/rewond to or the the
                time that the simulation should be run for with negative
                value indicating the time that the simulation should be
                rewond by (timedelta). If an integer is provided, it is
                assumed to be the number of days in a timedelta.

        """
        self.check_interactive()
        time = self.parse_time(time)
        if isinstance(time, datetime.timedelta):
            if time < datetime.timedelta(days=0):
                self.rewind(time=-time)
            else:
                self.fast_forward(time=time)
        else:
            if time < self.current_time:
                self.rewind(time=time)
            else:
                self.fast_forward(time=time)

    def fast_forward(
            self, time: Optional[Union[datetime.datetime,
                                       datetime.timedelta,
                                       int, str]] = None,
            dont_record_trace: Optional[bool] = False,
    ) -> None:
        r"""Fast forward the simulation to the desired time.

        Args:
            time: Time that simulation should be run to or the the
                time that the simulation should be run for (timedelta).
            dont_record_trace: If True, don't record the trace before
                continuing.

        """
        self.check_interactive()
        if time is None:
            time = self.end_time
        time = self.parse_time(time)
        if isinstance(time, datetime.timedelta):
            time = min(self.current_time + time, self.end_time)
        if time <= self.current_time:
            return
        if time > self.end_time:
            logger.warning(f"Cannot fast-forward to {time} from "
                           f"{self.current_time}. It exceeds "
                           f"the simulation end time {self.end_time}")
            time = self.end_time
        if time <= self.current_time:
            # if self.current_time == self.end_time:
            #     self._resume()
            return
        if not dont_record_trace:
            logger.info(f"Fast-forward to {time} from "
                        f"{self.current_time}")
        while ((self.is_running and self.current_time < time
                and not self.is_complete)):
            if dont_record_trace:
                self._resume(wait=True)
                self.perform_scheduled_operations()
            else:
                self.resume(wait=True)

    def rewind(self, time: Optional[Union[datetime.datetime,
                                          datetime.timedelta,
                                          int, str]] = None) -> None:
        r"""Rewind the simulation to a previous time.

        Args:
            time: Time to rewind to or time to rewind by (timedelta).

        """
        self.check_interactive()
        if time is None:
            time = self.start_time
        time = self.parse_time(time)
        if isinstance(time, datetime.timedelta):
            time = max(self.current_time - time, self.start_time)
        if time < self.start_time:
            logger.warning(f"Cannot rewind to {time} from "
                           f"{self.current_time}. It preceeds "
                           f"the simulation start time {self.start_time}")
            time = self.start_time
        if time >= self.current_time:
            return
        logger.info(f"Rewinding to {time} from {self.current_time}")
        history = self.history
        trace = self.trace
        self.reset()
        if self.current_time < time:
            times = sorted(list(set(itertools.chain(history.keys(),
                                                    trace.keys()))))
            for t in times:
                if t > time:
                    break
                self.fast_forward(t, dont_record_trace=True)
                if t in history:
                    for action in history[t]:
                        logger.debug(f"Replaying t={t}: {action}")
                        self.perform_operation(action)
                if t in trace:
                    self.record_trace()
        if time > self.current_time:
            self.fast_forward(time, dont_record_trace=True)

    def perform_scheduled_operations(self) -> None:
        r"""Complete any scheduled actions for the current time."""
        for t, action in self.operation_schedule.items_records(
                maxtime=self.current_time, mark_completed=True):
            assert t <= self.current_time
            logger.debug(f"Performing scheduled action at "
                         f"t={self.current_time} "
                         f"(scheduled for {t}): {action}")
            self.perform_operation(action, dont_record=True)

    def resume(self, wait: Optional[bool] = False,
               dont_record_trace: Optional[bool] = False) -> dict:
        r"""Resume the simulation.

        Args:
            wait: If True, wait for the simulation to pause.
            dont_record_trace: If True, don't record the trace before
                continuing.

        Returns:
            dict: Map of output_vars values prior to resuming the
                simulation. If output_vars is not set, this will be empty.

        """
        self.check_interactive()
        out = None
        if not dont_record_trace:
            out = self.record_trace()
        if self.timestep and self.timestep > self.MINIMUM_TIMESTEP:
            self.fast_forward(self.timestep, dont_record_trace=True)
            return out
        self._resume(wait=wait)
        self.perform_scheduled_operations()
        return out

    @abstractmethod
    def _resume(self, wait: Optional[bool] = False) -> None:
        r"""Resume the simulation.

        Args:
            wait: If True, wait for the simulation to pause.

        """
        raise NotImplementedError  # pragma: no cover


class BaseModelLLMPromptGenerator(BaseModel, ABC):
    r"""Generate LLM prompts for environments.

    This class handles the creation of system prompts and turn prompts
    for LLM-based agricultural management agents.
    """

    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    VALID_THINKING_MODES: ClassVar[set] = {"minimal", "grounding_decision"}
    THINKING_MODE_ALIASES: ClassVar[dict] = {
        "think": "grounding_decision",
    }
    DEFAULT_REWARD: ClassVar[str] = ""
    DEFAULT_STATE_DESCRIPTOR: ClassVar[str] = ""
    DEFAULT_DESC_MAP: ClassVar[dict] = {}

    _cached_properties: dict = PrivateAttr(default_factory=dict)

    num_levels: Optional[int] = Field(
        default=4,
        description="Number of levels per action if not specified in "
                    "actions (0 for continuous).")
    intervention_interval: Optional[
        Union[int, datetime.timedelta]] = Field(
        default=7, description="Days between decisions.")
    output_vars: Optional[List[str]] = Field(
        default=None,
        description="List of observation variable names.")
    desc_map: Optional[Dict[str, Tuple[str, str]]] = Field(
        default=None,
        description="Custom description mapping for variables.")
    actions: Optional[Union[dict, ModelActionSet]] = Field(
        default=None,
        description="Custom description mapping for actions.")
    reward: Optional[str] = Field(
        default=None,
        description="Description of the reward that should be used.")
    state_descriptor: Optional[str] = Field(
        default=None,
        description="Description of the overall type of state "
                    "information.")
    allow_donothing: Optional[bool] = Field(
        default=True,
        description="Include non-action as a possible action.")
    exclusive: Optional[bool] = Field(
        default=True,
        description="Don't allow more than one action per step.")
    require_think: bool = Field(
        default=False,
        description="Whether to require thinking before answering.")
    thinking_mode: str = Field(
        default="grounding_decision",
        description="Thinking prompt variant when require_think=True. "
                    "Supported values: \"minimal\", \"think\" (alias of "
                    "\"grounding_decision\"), \"grounding_decision\".")
    think_tag: str = Field(
        default="think",
        description="Tag name for thinking (default: \"think\", e.g. "
                    "\"tool_call\").")
    answer_tag: str = Field(
        default="answer",
        description="Tag name for answer (default: \"answer\").")
    for_human: Optional[bool] = Field(
        default=False,
        description="Generate prompts that are human friendly")

    @model_validator(mode="after")
    def _normalize_fields(self) -> "BaseModelLLMPromptGenerator":
        r"""Resolve class-attribute defaults and normalize fields."""
        self.output_vars = self.output_vars or []
        self.desc_map = self.desc_map or self.DEFAULT_DESC_MAP
        self.reward = self.reward or self.DEFAULT_REWARD
        self.state_descriptor = (
            self.state_descriptor or self.DEFAULT_STATE_DESCRIPTOR)
        if self.state_descriptor:
            self.state_descriptor = self.state_descriptor.strip() + " "
        self.thinking_mode = self._normalize_thinking_mode(
            self.thinking_mode)
        self.actions = ModelActionSet.create(
            self.actions or {},
            num_levels=self.num_levels,
            allow_donothing=self.allow_donothing,
            exclusive=self.exclusive,
        )
        return self

    @readonly_cached_property
    def reward_inline(self) -> str:
        r"""str: Version of the reward for inclusion in statements."""
        return self.reward.lower().strip(".")

    @readonly_cached_property
    def state_grounding(self) -> str:
        r"""str: State grounding description."""
        return (
            f"State grounding: describe the current "
            f"{self.state_descriptor}state, the main limiting "
            f"factor and any missing information based on the "
            f"current observations"
        )

    @abstractmethod
    def turn_context(self, observation: np.ndarray) -> str:
        r"""Generate a string to summarize the current turn at a high
        level with the context of the simulation.

        Args:
            observation: Current state.

        Returns:
            str: Turn summary.

        """
        raise NotImplementedError  # pragma: no cover

    @classmethod
    def _normalize_thinking_mode(cls, thinking_mode: str) -> str:
        """Normalize and validate the thinking mode name."""
        normalized = str(thinking_mode).strip().lower().replace("-", "_")
        normalized = cls.THINKING_MODE_ALIASES.get(normalized, normalized)
        if normalized not in cls.VALID_THINKING_MODES:
            valid = ", ".join(
                sorted(cls.VALID_THINKING_MODES
                       | set(cls.THINKING_MODE_ALIASES)))
            raise ValueError(
                f"Invalid thinking_mode '{thinking_mode}'. Expected one "
                f"of: {valid}")
        return normalized

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Generate the system prompt for the LLM agent.

        Returns:
            System prompt string

        """
        raise NotImplementedError  # pragma: no cover

    def get_turn_prompt(self, observation: np.ndarray) -> str:
        """Generate the complete per-turn user prompt.

        Supports plain-answer mode plus two thinking guidance variants.
        Structure: intro → observation → actions → guidance → format.

        """
        output_vars = self.output_vars
        if not output_vars:
            raise ValueError("output_vars must be provided in __init__")

        # ── 1. Intro ────────────────────────────────────────────────
        intro = self.turn_context(observation)

        bridge = (
            "Below is the current observation for this step."
        )

        # ── 2. Observation block ────────────────────────────────────
        obs_sections = {}
        for key, value in zip(output_vars, observation):
            section, desc = self.desc_map.get(key, ("Other", key))
            if section == "Timeline":
                continue
            obs_sections.setdefault(section, [])
            obs_sections[section].append(f"- {desc}: {value:.4g}")
        obs_lines = []
        for section, section_lines in obs_sections.items():
            obs_lines.append(f"[{section}]")
            obs_lines += section_lines

        # ── 3. Action options ───────────────────────────────────────
        action_lines = self.actions.description_lines.copy()
        example_action = self.actions.example_description

        # ── 4. Decision guidance (varies by require_think × thinking_mode)
        if self.for_human:
            pass
        elif not self.require_think:
            guidance_intro = (
                "Please consider the following when making a decision:"
            )
            action_lines.extend([
                "",
                guidance_intro,
                f"1. {self.state_grounding}",
                f"2. Decision: determine which available action is most "
                f"likely to {self.reward_inline} at this step",
            ])
        elif self.thinking_mode == "grounding_decision":
            action_lines.extend([
                "",
                "Please reason briefly before action about:",
                f"1. {self.state_grounding}",
                f"2. Decision: determine which available action is most "
                f"likely to {self.reward_inline} at this step",
            ])
        else:
            action_lines.extend([
                "",
                "Please think about your choice before answering.",
            ])

        # ── 5. Response format (varies by require_think) ───────────
        at = self.answer_tag
        if self.for_human:
            action_lines.extend([
                "",
                f"Example: {example_action}",
            ])
        elif self.require_think:
            tt = self.think_tag
            if self.thinking_mode == "grounding_decision":
                action_lines.extend([
                    "",
                    "Keep the reasoning concise and decision-focused. "
                    "Do not restate the full input.",
                    "",
                    f"Respond using the exact format: <{tt}> ... </{tt}> "
                    f"<{at}> ... </{at}> with no extra text.",
                    "",
                    f"Example: <{tt}>[reasoning content]</{tt}> "
                    f"<{at}>{example_action}</{at}>",
                ])
            else:
                action_lines.extend([
                    "",
                    f"Respond using the exact format: <{tt}> ... </{tt}> "
                    f"<{at}> ... </{at}> with no extra text.",
                    "",
                    f"Example: <{tt}>[reasoning content]</{tt}> "
                    f"<{at}>{example_action}</{at}>",
                ])
        else:
            action_lines.extend([
                "",
                f"Respond using the exact format: <{at}> ... </{at}> "
                f"with no extra text.",
                "",
                f"Example: <{at}>{example_action}</{at}>",
            ])

        # ── Assemble (sections joined by blank lines) ───────────────
        sections = [intro, bridge]
        sections.append(
            f"<current observation>\n{chr(10).join(obs_lines)}\n"
            f"</current observation>"
        )
        sections.append("\n".join(action_lines))
        return "\n\n".join(sections)

    def describe_action(self, action_id: Union[int, dict, tuple]) -> str:
        """Convert action ID to natural language description.

        Args:
            action_id: Integer action ID from the environment

        Returns:
            Natural language description in <answer>...</answer> format

        """
        at = self.answer_tag
        try:
            action = self.actions.action2description(action_id)
            return f"<{at}>{action}</{at}>"
        except BaseException:
            return f"<{at}>Unknown action {action_id}.</{at}>"

    def parse_action_response(
            self, response: str) -> Optional[Union[int, dict, tuple]]:
        """Parse LLM response to extract action ID.

        Both modes use strict fullmatch — any extra content is invalid.
        Model-inherent thinking is extracted by the model interface layer
        before the response reaches this method.

        - ``require_think=True``:  ``<tag>...</tag><answer>...</answer>``
        - ``require_think=False``: ``<answer>...</answer>`` only

        """
        if self.for_human:
            action_text = response
        else:
            at = re.escape(self.answer_tag)
            if self.require_think:
                tt = re.escape(self.think_tag)
                m = re.fullmatch(
                    rf"\s*<{tt}>(.*?)</{tt}>\s*<{at}>(.*?)</{at}>\s*",
                    response,
                    re.DOTALL,
                )
            else:
                m = re.fullmatch(
                    rf"\s*<{at}>(.*?)</{at}>\s*",
                    response,
                    re.DOTALL,
                )
            if m is None:
                return None
            action_text = m.group(m.lastindex).strip()
        try:
            return self.actions.description2action(action_text)
        except InvalidActionError:
            return None

    @classmethod
    def from_env(
            cls,
            env: "BaseModelEnv",
            **kwargs: Any
    ) -> "BaseModelLLMPromptGenerator":
        """Create prompt generator from a model gym environment.

        Args:
            env: model gym environment instance
            **kwargs: Additional keyword arguments are passed to the
                class constructor.

        Returns:
            BaseModelLLMPromptGenerator instance configured for the
                environment.

        """
        return cls(
            num_levels=env.num_levels,
            intervention_interval=env.intervention_interval,
            output_vars=env.output_vars,
            actions=env.actions,
            allow_donothing=env.allow_donothing,
            exclusive=env.exclusive,
            # REWARD
            **kwargs
        )


class _ModelEnvMeta(type(BaseModel)):
    r"""Metaclass that registers env subclasses by simulator name.

    Subclasses of ``BaseModelEnv`` that set the ``MODEL_ENGINE_CLASS``
    class variable are automatically registered so that they can be
    looked up by name via the ``get_simulator_env`` method.

    """

    _registry: Dict[str, type] = {}

    def __new__(mcs, name: str, bases: Tuple[type, ...],
                namespace: Dict[str, Any], **kwargs: Any):
        r"""Create and return a new instance."""
        cls = super().__new__(mcs, name, bases, namespace, **kwargs)
        simulator_engine = namespace.get('MODEL_ENGINE_CLASS', None)
        simulator_name = None
        if simulator_engine is not None:
            simulator_name = simulator_engine._MODEL_NAME
        if isinstance(simulator_name, str) and simulator_name:
            actions = list(simulator_engine.AVAILABLE_ACTION_MAP.keys())
            simulator_engine.model_fields["actions"].json_schema_extra = {
                "items": {
                    "type": "string",
                    "enum": actions,
                },
            }
            mcs._registry[simulator_name] = cls
        return cls

    @classmethod
    def get_simulator_env(mcs, name: str) -> type:
        r"""Get the env class registered for a simulator name.

        Args:
            name: Name of the simulator to get the env class for.

        Returns:
            type: Env class registered for the simulator name.

        """
        try:
            return mcs._registry[name]
        except KeyError:
            raise ValueError(f"Unsupported simulator \"{name}\"") \
                from None

    @classmethod
    def registered_simulators(mcs) -> List[str]:
        r"""Get the names of all registered simulators.

        Returns:
            List[str]: Names of the registered simulators.

        """
        return sorted(mcs._registry)


class BaseModelEnv(BaseModel, gym.Env, metaclass=_ModelEnvMeta):
    r"""Base model environment."""

    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    # gym.Env class attributes (not model fields)
    metadata: ClassVar[dict] = {"render_modes": []}
    render_mode: ClassVar[Optional[str]] = None
    spec: ClassVar[Any] = None
    action_space: Any = Field(
        default=None, description="Action space.")
    observation_space: Any = Field(
        default=None, description="Observation space.")

    # Class attributes
    MODEL_ENGINE_CLASS: ClassVar[Any] = None
    LLM_PROMPT_GENERATOR_CLASS: ClassVar[Any] = None
    DEFAULT_ACTIONS: ClassVar[list] = []
    DEFAULT_REVENUE_VAR: ClassVar[dict] = {}

    # Model fields
    model_file: Optional[Union[str, List[str],
                               CliSuppress[BaseModelFile]]] = Field(
        default=None,
        description="Path to one or more model input files.")
    start_time: Optional[datetime.datetime] = Field(
        default=None, description="Simulation start time.")
    end_time: Optional[datetime.datetime] = Field(
        default=None, description="Simulation end time.")
    intervention_interval: Optional[
        Union[int, datetime.timedelta]] = Field(
        default=7,
        description="Time between decisions. If an integer is provided, "
                    "the units will be assumed to be days.")
    output_vars: Optional[List[str]] = Field(
        default=None, description="List of observation variable names.")
    num_levels: Optional[int] = Field(
        default=4,
        description="Number of levels per action if not specified in "
                    "actions (0 for continuous, -1 for boolean).")
    actions: Optional[Union[List[str], dict, ModelActionSet]] = Field(
        default=None,
        description="Names of actions or custom description mapping "
                    "for actions.")
    revenue_var: Optional[Dict[str, Union[str, float]]] = Field(
        default=None,
        description="Description of how profit should be calculated from "
                    "an output variable.")
    model_param: Optional[dict] = Field(
        default=None,
        description="Initial model parameters to set in the model file "
                    "and/or when the simulation begins.")
    action_param: Optional[dict] = Field(
        default=None,
        description="Action parameters to use keyed to action names.")
    allow_donothing: Optional[bool] = Field(
        default=True,
        description="Include non-action as a possible action.")
    exclusive: Optional[bool] = Field(
        default=True,
        description="Don't allow more than one action per step.")
    scale_action_amounts_by_interval: Optional[bool] = Field(
        default=False,
        description="If True, scale action amounts by the intervention "
                    "interval.")

    def model_post_init(self, __context: Any) -> None:
        r"""Initialize the environment.

        Args:
            model_file: Path to one or more model input files.
            start_time: Simulation start time.
            end_time: Simulation end time.
            intervention_interval: Time between decisions. If an integer
                is provided, the units will be assumed to be days.
            output_vars: List of observation variable names.
            num_levels: Number of levels per action if not specified in
                actions (0 for continuous, -1 for boolean).
            actions: Names of actions to include or custom description
                mapping for actions.
            revenue_var: Description of how profit should be calculated
                from an output variable.
            model_param: Initial model parameters to set in the model
                file and/or when the simulation begins.
            action_param: Action parameters to use keyed to action names.
            allow_donothing: Include non-action as a possible action.
            exclusive: Don't allow more than one action per step.
            scale_action_amounts_by_interval: If True, scale action
                amounts by the intervention interval.
            **kwargs: Additional keyword arguments are passed to the
                model engine constructor.

        """
        self.model_kwargs = dict(self.model_extra or {})
        self.intervention_interval = (
            datetime.timedelta(self.intervention_interval)
            if isinstance(self.intervention_interval, int)
            else self.intervention_interval
        )
        self.output_vars = self.output_vars or []
        self.revenue_var = self.revenue_var or copy.deepcopy(
            self.DEFAULT_REVENUE_VAR)
        if self.actions is None:
            self.actions = self.DEFAULT_ACTIONS
        self.actions = self.MODEL_ENGINE_CLASS._check_actions(
            self.actions,
            num_levels=self.num_levels,
            allow_donothing=self.allow_donothing,
            exclusive=self.exclusive,
            default_action_map=self.MODEL_ENGINE_CLASS.AVAILABLE_ACTION_MAP,
        )
        if self.action_param:
            for k, v in self.action_param.items():
                self.actions.set_param(v, action=k)
        if self.scale_action_amounts_by_interval:
            self.actions.scale_action_amounts(
                float(self.intervention_interval.days)
            )

        self.model = self.create_model(**self.model_kwargs)
        self.model.start()
        if self.start_time is None:
            self.start_time = self.model.start_time
        if self.end_time is None:
            self.end_time = self.model.end_time
        if not self.output_vars:
            self.output_vars = self.model.output_vars
        if self.revenue_var:
            self.output_vars = [self.revenue_var["name"]] + [
                k for k in self.output_vars
                if k != self.revenue_var["name"]
            ]

        # Define what actions are available (bounds for each parameter)
        self.action_space = self.actions.space

        # Define what the agent can observe (bounds for each output)
        self.observation_space = gym.spaces.Box(
            shape=(len(self.output_vars, ), ),
            low=-np.inf, high=np.inf,
            dtype=np.float64,
        )

        self.log = self._init_log()

    @property
    def current_time(self) -> datetime.datetime:
        r"""datetime.dateime: Current time."""
        return self.model.current_time

    @property
    def intervention_timedelta(self) -> datetime.timedelta:
        r"""datetime.timedelta: Intervention interval as delta."""
        if isinstance(self.intervention_interval, datetime.timedelta):
            return self.intervention_interval
        return datetime.timedelta(self.intervention_interval)

    def get_output_vars(self) -> List[str]:
        r"""Get the output variables specified by the model file.

        Returns:
            list: Output variables

        """
        return self.output_vars

    def _init_log(self) -> dict:
        r"""Initialize the log."""
        return {
            "action": dict(),
            "obs": dict(),
            "cost": dict(),
            "reward": dict(),
            "time": dict(),
        }

    def _log(self, action: dict, obs: dict, reward: float) -> None:
        """Log the outputs into the log dictionary

        Args:
            obs: The observation
            action: The action taken by the agent
            reward: The reward

        """
        self.log["action"][self.current_time] = action
        self.log["obs"][self.current_time] = obs
        self.log["cost"][self.current_time] = self._get_cost(action)
        self.log["reward"][self.current_time] = reward
        self.log["time"][self.current_time] = self.current_time

    def create_model(self, **kwargs: Any) -> BaseModelEngine:
        r"""Create a new model engine."""
        return self.MODEL_ENGINE_CLASS(
            model_file=self.model_file,
            start_time=self.start_time,
            end_time=self.end_time,
            actions=self.actions,
            param=self.model_param,
            **kwargs
        )

    def close(self) -> None:
        r"""Close the environment."""
        self.model.stop(cleanup=True)
        super().close()

    def get_llm_prompt_generator(
            self, **kwargs: Any) -> "BaseModelLLMPromptGenerator":
        r"""Create an LLM prompt generator for this environment.

        Args:
            **kwargs: Keyword arguments are passed to the from_env
                method of the LLM_PROMPT_GENERATOR_CLASS type.

        Returns:
            BaseModelLLMPromptGenerator: LLM prompt generator.

        """
        return self.LLM_PROMPT_GENERATOR_CLASS.from_env(self, **kwargs)

    def _get_cost(self, action: dict) -> float:
        r"""Calculate the cost of the current action.

        Args:
            action: Current action.

        Returns:
            float: Action cost.

        """
        out = 0.0
        for k, v in action.items():
            out += self.actions[k].args2cost(v)
        return out

    def _get_revenue(self, obs: dict) -> float:
        r"""Calculate the revenue based on the current observation.

        Args:
            obs: Current observation.

        Returns:
            float: Revenue.

        """
        if not self.revenue_var:
            raise NotImplementedError(
                "Provide revenue_var or override the _get_reward method")
        return (
            obs[self.revenue_var["name"]]
            * self.revenue_var.get("cost", 1)
        )

    def _get_reward(self, action: dict, observation) -> float:
        r"""Calculate the reward from the current observation.

        Args:
            observation: Observation to calculate the reward for.

        Returns:
            float: Reward value.

        """
        if not self.revenue_var:
            raise NotImplementedError(
                "Provide revenue_var or override the _get_reward method")
        revenue = self._get_revenue(observation)
        cost = (
            sum(v for v in self.log["cost"].values())
            + self._get_cost(action)
        )
        return revenue - cost

    def _get_obs(self) -> np.ndarray:
        r"""Observe the current state of the model.

        Returns:
            dict: Output state properties.

        """
        return self.model.getvars(self.output_vars)

    def _process_observation(self, observation: dict) -> np.ndarray:
        r"""Force the observations into the expected format.

        Args:
            observation: Raw observations.

        Returns:
            np.ndarray: Array of observations parameters.

        """
        observation = np.array(list(observation.values()))
        for i in range(len(observation)):
            if isinstance(observation[i], datetime.date):
                observation[i] = int(observation[i].strftime("%Y%m%d"))
            if isinstance(observation[i], str):
                observation[i] = 0
        return observation.astype("float64")

    def reset(self, seed: Optional[int] = None,
              options: Optional[dict] = None) -> tuple[np.ndarray, dict]:
        r"""Start a new episode.

        Args:
            seed: Random seed for reproducible episodes
            options: Additional configuration

        Returns:
            tuple: (observation, info) for the initial state

        """
        # IMPORTANT: Must call this first to seed the random number generator
        # TODO: Process options
        super().reset(seed=seed)
        self.log = self._init_log()
        self.model.reset()
        observation = self._get_obs()
        return self._process_observation(observation), self.log

    def step(self,
             action: Union[int, np.ndarray]
             ) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one timestep within the environment.

        Args:
            action: The action to take (modification of state variable).

        Returns:
            tuple: (observation, reward, terminated, truncated, info)

        """
        action_dict = self.actions.action2args(action)
        self.model.actvars(action_dict)
        self.model.fast_forward(self.intervention_timedelta)
        observation = self._get_obs()
        reward = self._get_reward(action_dict, observation)
        terminated = (not self.model.is_running)
        truncated = self.model.is_complete
        self._log(action_dict, observation, reward)
        return (self._process_observation(observation), reward,
                terminated, truncated, self.log)

    @classmethod
    def create_interactive_for_human(cls, **kwargs: Any) -> "BaseModelEnv":
        r"""Create an environment for running the simulator with
        human interaction.

        Args:
            **kwargs: Keyword arguments are passed to the environment
                constructor.

        Returns:
            BaseModelEnv: New environment.

        """
        kwargs.setdefault("num_levels", 0)
        kwargs.setdefault("exclusive", True)
        kwargs.setdefault("allow_donothing", True)
        kwargs.setdefault("require_think", False)
        actions = kwargs.pop("actions", list(
            cls.MODEL_ENGINE_CLASS.AVAILABLE_ACTION_MAP.keys()))
        if isinstance(actions, list):
            actions = actions + [
                k for k in
                cls.MODEL_ENGINE_CLASS.CONTROL_ACTION_MAP.keys()
                if k not in actions
            ]
        return cls(actions=actions, **kwargs)

    def run_interactive_for_human(self):
        r"""Run the environment asking for human input on what actions
        should be performed."""
        prompt_generator = self.get_llm_prompt_generator(for_human=True)
        raw_obs, _ = self.reset()
        prompt_suffix = '\n\nWhat would you like to do? [CONTINUE]'
        donothin_action = prompt_generator.actions.donothin_action
        assert donothin_action is not None  # DEBUG
        while self.model.is_running and not self.model.is_complete:
            response = promptuser(
                prompt_generator.get_turn_prompt(raw_obs)
                + f"{prompt_suffix}: "
            )
            action_id = None
            while action_id != donothin_action:
                while action_id is None:
                    if not response:
                        action_id = donothin_action
                    else:
                        action_id = prompt_generator.parse_action_response(
                            response)
                    if action_id is None:
                        response = promptuser(
                            f"Invalid response. {prompt_suffix}: ")
                self.model.actvars(
                    self.actions.action2args(action_id))
                if action_id != donothin_action:
                    action_id = None
                    response = promptuser("Anything else? [CONTINUE]: ")
            if self.model.is_running and not self.model.is_complete:
                raw_obs = self.step(action_id)[0]
