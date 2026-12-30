# Copyright 2021 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Implementation for the exponential moving average operator."""

from typing import Dict, Optional

import numpy as np

from temporian.core.operators.window.exponential_moving_average import (
    ExponentialMovingAverageOperator,
)
from temporian.implementation.numpy import implementation_lib
from temporian.implementation.numpy.data.dtype_normalization import (
    tp_dtype_to_np_dtype,
)
from temporian.implementation.numpy.data.event_set import EventSet, IndexData
from temporian.implementation.numpy.operators.base import OperatorImplementation


def exponential_moving_average(
    timestamps: np.ndarray,
    values: np.ndarray,
    window_length: float,
    sampling_timestamps: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Computes the exponential moving average of a single feature.

    The average of an event is a weighted average of its value and of the
    average of the previous event, where the weight of the previous average is
    `exp(-2 * delta / window_length)`, with `delta` the time elapsed between
    the two events. The first event's average is its own value.

    Args:
        timestamps: Timestamps of the events, sorted.
        values: Value of the feature, one per event.
        window_length: Length of the equivalent simple moving average window.
        sampling_timestamps: Timestamps to compute the average at. If not
            provided, the input timestamps are used.

    Returns:
        The exponential moving average of the feature, as a float64 array.
    """

    num_events = len(values)

    # Average after each event. The average is missing until the first event
    # with a non-missing value.
    averages = np.full((num_events,), np.nan, dtype=np.float64)

    average = np.nan
    last_timestamp = None
    for event_idx in range(num_events):
        value = values[event_idx]
        timestamp = timestamps[event_idx]

        # Missing values are ignored: they do not update the average, so that
        # the next event is weighted by the time elapsed since the last
        # observed value.
        if not np.isnan(value):
            if last_timestamp is None:
                average = float(value)
            else:
                delta = timestamp - last_timestamp
                if delta > 0:
                    # Generalization of the classical alpha = 2 / (N + 1)
                    # smoothing factor to events that are not evenly spaced.
                    alpha = 1.0 - np.exp(-2.0 * delta / window_length)
                else:
                    # Events sharing a timestamp: the last value replaces the
                    # previous one in the average.
                    alpha = 1.0
                average = (1.0 - alpha) * average + alpha * float(value)
            last_timestamp = timestamp

        averages[event_idx] = average

    if sampling_timestamps is None:
        # Missing values in the input are reported as missing values.
        return np.where(np.isnan(values), np.nan, averages)

    # For each sampling timestamp, the average computed with the events at or
    # before it.
    last_event_idx = (
        np.searchsorted(timestamps, sampling_timestamps, side="right") - 1
    )
    sampled = np.full((len(sampling_timestamps),), np.nan, dtype=np.float64)
    has_event = last_event_idx >= 0
    sampled[has_event] = averages[last_event_idx[has_event]]
    return sampled


class ExponentialMovingAverageNumpyImplementation(OperatorImplementation):
    """Numpy implementation of the exponential moving average operator."""

    def __init__(self, operator: ExponentialMovingAverageOperator) -> None:
        super().__init__(operator)
        assert isinstance(operator, ExponentialMovingAverageOperator)

    def __call__(
        self, input: EventSet, sampling: Optional[EventSet] = None
    ) -> Dict[str, EventSet]:
        assert isinstance(self.operator, ExponentialMovingAverageOperator)

        assert self.operator.has_sampling == (sampling is not None)
        window_length = self.operator.window_length

        output_schema = self.output_schema("output")
        output_evset = EventSet(data={}, schema=output_schema)

        # The output follows the sampling if there is one. An index present in
        # the input but not in the sampling is not in the output, and an index
        # present in the sampling but not in the input is all missing.
        sampled_evset = sampling if sampling is not None else input

        for index_key, sampled_data in sampled_evset.data.items():
            output_timestamps = sampled_data.timestamps
            num_outputs = len(output_timestamps)

            if index_key in input.data:
                index_data = input.data[index_key]
                features = [
                    exponential_moving_average(
                        timestamps=index_data.timestamps,
                        values=index_data.features[feature_idx],
                        window_length=window_length,
                        sampling_timestamps=(
                            output_timestamps if sampling is not None else None
                        ),
                    ).astype(tp_dtype_to_np_dtype(feature.dtype), copy=False)
                    for feature_idx, feature in enumerate(
                        output_schema.features
                    )
                ]
            else:
                features = [
                    np.full(
                        (num_outputs,),
                        np.nan,
                        dtype=tp_dtype_to_np_dtype(feature.dtype),
                    )
                    for feature in output_schema.features
                ]

            output_evset.set_index_value(
                index_key,
                IndexData(
                    features=features,
                    timestamps=output_timestamps,
                    schema=output_schema,
                ),
                normalize=False,
            )

        return {"output": output_evset}


implementation_lib.register_operator_implementation(
    ExponentialMovingAverageOperator,
    ExponentialMovingAverageNumpyImplementation,
)
