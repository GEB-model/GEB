"""Workflow helpers used in the GEB."""

from collections.abc import Sequence
from time import time
from typing import Literal, overload

import numpy as np

from geb.geb_types import ArrayFloat
from geb.store import DynamicArray


class TimingModule:
    """A timing module to measure the time taken for different parts of a workflow."""

    def __init__(self, name: str) -> None:
        """Initializes the TimingModule with a name and starts the timer.

        Args:
            name: The name of the timing module. Will be used when printing the timing results.
        """
        self.name: str = name
        self.times: list[float] = [time()]
        self.split_names: list[str] = []

    def finish_split(self, name: str) -> None:
        """Finish split with with name given.

        Appends the current time and the name of the split to their respective lists, which will be
        used to calculate the time taken for each split and the total time when converting to string.

        Args:
            name: The name of the split. This is the name of the previous split.
        """
        self.times.append(time())
        self.split_names.append(name)

    def add_split_duration(self, name: str, duration: float) -> None:
        """Add a split with an explicitly provided duration.

        Args:
            name: The name of the split.
            duration: Duration of the split in seconds.
        """
        last_time: float = self.times[-1]
        self.times.append(last_time + duration)
        self.split_names.append(name)

    def __str__(self) -> str:
        """Converts the timing information into a readable string format for logging or display.

        Returns:
            A formatted string summarizing the time taken for each split and the total time.
        """
        messages = []
        for i in range(1, len(self.times)):
            time_difference = self.times[i] - self.times[i - 1]
            messages.append(
                "{}: {:.4f}s".format(self.split_names[i - 1], time_difference)
            )

        # Calculate total time
        total_time = self.times[-1] - self.times[0]
        messages.append("Total: {:.4f}s".format(total_time))

        to_print = ", ".join(messages)
        to_print = "{} - {}".format(self.name, to_print)

        return to_print


@overload
def balance_check(
    name: str,
    how: str = "cellwise",
    influxes: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    outfluxes: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    prestorages: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    poststorages: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    tolerance: float = 1e-10,
    error_identifiers: dict = {},
    raise_on_error: bool = False,
    return_max_imbalance_index: Literal[False] = False,
) -> bool: ...


@overload
def balance_check(
    name: str,
    how: str = "cellwise",
    influxes: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    outfluxes: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    prestorages: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    poststorages: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    tolerance: float = 1e-10,
    error_identifiers: dict = {},
    raise_on_error: bool = False,
    return_max_imbalance_index: Literal[True] = ...,
) -> tuple[Literal[False], int] | tuple[Literal[True], None]: ...


def balance_check(
    name: str,
    how: str = "cellwise",
    influxes: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    outfluxes: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    prestorages: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    poststorages: Sequence[
        ArrayFloat | np.floating | DynamicArray | np.ndarray | float
    ] = (),
    tolerance: float = 1e-10,
    error_identifiers: dict = {},
    raise_on_error: bool = False,
    return_max_imbalance_index: bool = False,
) -> bool | tuple[Literal[False], int] | tuple[Literal[True], None]:
    """Check the balance of a system, usually for water.

    Essentially checks that influxes + prestorages = outfluxes + poststorages,
    within a given tolerance.

    Args:
        name: Name of the balance check, used for printing.
        how: Method to use for balance check, either 'cellwise' or 'sum'.
        influxes: List of influx arrays.
        outfluxes: List of outflux arrays.
        prestorages: List of pre-storage arrays.
        poststorages: List of post-storage arrays.
        tolerance: tolerance for the balance check.
        error_identifiers: Dictionary of identifiers to help locate errors, e.g. {'x': x_array, 'y': y_array}.
            Can only be used with how='cellwise'.
            When an error is found, the values of these identifiers at the location of the maximum error will be printed.
        raise_on_error: Whether to raise an error if the balance check fails.
        return_max_imbalance_index: Whether to return the maximum imbalance instead of a boolean.
            Only applicable when how='cellwise'.

    Returns:
        True if the balance check passes, False otherwise.

    Raises:
        ValueError: If NaN values are found in the balance calculation and raise_on_error is True.
        AssertionError: If the balance check fails and raise_on_error is True.
        ValueError: If return_max_imbalance_index is True when using 'sum' method.
    """
    income = 0
    out = 0
    store = 0

    if how == "cellwise":
        influx = np.add.reduce([np.asarray(x) for x in influxes])
        outflux = np.add.reduce([np.asarray(x) for x in outfluxes])
        prestorage = np.add.reduce([np.asarray(x) for x in prestorages])
        poststorage = np.add.reduce([np.asarray(x) for x in poststorages])

        balance = influx - outflux + prestorage - poststorage

        if np.isnan(balance).any():
            nan_indices: np.ndarray = np.where(np.isnan(balance))[0]
            nan_index: int = int(nan_indices[0])
            nan_msg: str = ""
            for kind, array in zip(
                ["influx", "outflux", "prestorage", "poststorage"],
                [influxes, outfluxes, prestorages, poststorages],
            ):
                for i, component in enumerate(array, start=1):
                    if np.isnan(component).any():
                        nan_msg = (
                            f"NaN values found in {kind} component {i} (1-indexed)."
                        )
                        break
                if nan_msg:
                    break
            else:
                nan_msg = (
                    "NaN values found in balance calculation, but could not identify"
                    " component (shouldn't happen)."
                )

            text: str = f"{nan_msg} First NaN at index {nan_index}."
            if error_identifiers:
                text += " Error identifiers: " + ", ".join(
                    f"{key}={value[nan_index]}"
                    for key, value in error_identifiers.items()
                )
            if name:
                print(name, text)
            else:
                print(text)

            if raise_on_error:
                raise ValueError(text)
            if return_max_imbalance_index:
                return False, nan_index
            else:
                return False

        if balance.size == 0:
            return True
        elif np.abs(balance).max() > tolerance:
            index = np.abs(balance).argmax()
            text = f"{balance[np.abs(balance).argmax()]} > tolerance {tolerance}, max imbalance at index {index}."

            if error_identifiers:
                text += " Error identifiers: " + ", ".join(
                    f"{key}={value[index]}" for key, value in error_identifiers.items()
                )
            if name:
                print(name, text)
            else:
                print(text)
            if raise_on_error:
                raise AssertionError(text)
            if return_max_imbalance_index:
                return False, index
            else:
                return False
        else:
            if return_max_imbalance_index:
                return True, None
            else:
                return True

    elif how == "sum":
        if return_max_imbalance_index:
            raise ValueError(
                "return_max_imbalance_index cannot be True when using 'sum' method."
            )
        assert not error_identifiers, (
            "Error identifiers not supported for 'sum' method."
        )
        for influx in influxes:
            income += float(np.sum(influx))
        for outflux in outfluxes:
            out += float(np.sum(outflux))
        for prestorage in prestorages:
            store += float(np.sum(prestorage))
        for poststorage in poststorages:
            store -= float(np.sum(poststorage))

        balance = abs(income + store - out)
        if np.isnan(balance):
            text = "Balance check failed, NaN values found."
            if name:
                print(name, text)
            else:
                print(text)
            if raise_on_error:
                raise ValueError(text)
            return False
        if balance > tolerance:
            text = f"{balance} is larger than tolerance {tolerance}"
            if name:
                print(name, text)
            else:
                print(text)
            if raise_on_error:
                raise AssertionError(text)
            return False
        else:
            return True
    else:
        raise ValueError(f"Method {how} not recognized.")
