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

from math import exp, nan

import numpy as np
from absl.testing import absltest
from absl.testing.parameterized import parameters, TestCase

from temporian.core.data.duration import seconds
from temporian.core.operators.window.exponential_moving_average import (
    ExponentialMovingAverageOperator,
)
from temporian.implementation.numpy.data.io import event_set
from temporian.test.utils import assertOperatorResult, f32, f64, i32


class ExponentialMovingAverageTest(TestCase):
    @parameters(
        {  # empty f32
            "feature": f32([]),
            "expected": f32([]),
        },
        {  # empty f64
            "feature": f64([]),
            "expected": f64([]),
        },
    )
    def test_empty(self, feature, expected):
        evset = event_set(timestamps=[], features={"a": feature})

        result = evset.exponential_moving_average(window_length=2.0)

        assertOperatorResult(
            self,
            result,
            event_set(
                timestamps=[],
                features={"a": expected},
                same_sampling_as=evset,
            ),
        )

    @parameters(
        {
            "window": 2.0,
            "feature": f64([1.0]),
            "expected": f64([1.0]),
        },
        {
            "window": 0.5,
            "feature": f64([5.0]),
            "expected": f64([5.0]),
        },
    )
    def test_single_event(self, window, feature, expected):
        evset = event_set(timestamps=[3.0], features={"a": feature})

        result = evset.exponential_moving_average(window_length=window)

        assertOperatorResult(
            self,
            result,
            event_set(
                timestamps=[3.0],
                features={"a": expected},
                same_sampling_as=evset,
            ),
        )

    def test_regular_timestamps(self):
        # Window of 2s, so the weight of the previous average is exp(-dt).
        evset = event_set(
            timestamps=[0, 1, 2, 5, 6],
            features={"a": f64([1.0, 2.0, 3.0, 4.0, 5.0])},
        )

        result = evset.exponential_moving_average(window_length=2.0)

        expected = event_set(
            timestamps=[0, 1, 2, 5, 6],
            features={
                "a": f64(
                    [
                        1.0,
                        1.6321205588,
                        2.4967852976,
                        3.9251593472,
                        4.6045882183,
                    ]
                )
            },
            same_sampling_as=evset,
        )
        assertOperatorResult(self, result, expected)

    def test_irregular_timestamps(self):
        # An event with a zero value decays exponentially with the time
        # elapsed, i.e. by exp(-2 * dt / window).
        evset = event_set(
            timestamps=[0, 1, 2, 3],
            features={"a": f64([1.0, 0.0, 0.0, 0.0])},
        )

        result = evset.exponential_moving_average(window_length=2.0)

        expected = event_set(
            timestamps=[0, 1, 2, 3],
            features={"a": f64([1.0, exp(-1), exp(-2), exp(-3)])},
            same_sampling_as=evset,
        )
        assertOperatorResult(self, result, expected)

    def test_missing_values_are_ignored(self):
        # Missing values are not used to compute the average, and the next
        # observed value is weighted by the time elapsed since the last
        # observed value.
        evset = event_set(
            timestamps=[1, 1.5, 2, 5, 20],
            features={"a": f64([10.0, nan, nan, 13.0, 14.0])},
        )

        result = evset.exponential_moving_average(window_length=1.0)

        expected = event_set(
            timestamps=[1, 1.5, 2, 5, 20],
            features={
                "a": f64([10.0, nan, nan, 12.99899361, 14.0]),
            },
            same_sampling_as=evset,
        )
        assertOperatorResult(self, result, expected)

    def test_missing_values_only(self):
        evset = event_set(
            timestamps=[1, 2],
            features={"a": f64([nan, nan])},
        )

        result = evset.exponential_moving_average(window_length=1.0)

        expected = event_set(
            timestamps=[1, 2],
            features={"a": f64([nan, nan])},
            same_sampling_as=evset,
        )
        assertOperatorResult(self, result, expected)

    def test_duplicate_timestamps(self):
        # Events sharing a timestamp replace each other in the average.
        evset = event_set(
            timestamps=[0, 0, 1],
            features={"a": f64([1.0, 3.0, 4.0])},
        )

        result = evset.exponential_moving_average(window_length=2.0)

        expected = event_set(
            timestamps=[0, 0, 1],
            features={"a": f64([1.0, 3.0, 3.6321205588])},
            same_sampling_as=evset,
        )
        assertOperatorResult(self, result, expected)

    def test_multiple_indexes(self):
        evset = event_set(
            timestamps=[1, 2, 3, 1, 2, 3],
            features={
                "x": f64([1.0, 2.0, 3.0, 10.0, 20.0, 30.0]),
                "y": ["a", "a", "a", "b", "b", "b"],
            },
            indexes=["y"],
        )

        result = evset.exponential_moving_average(window_length=2.0)

        expected = event_set(
            timestamps=[1, 2, 3, 1, 2, 3],
            features={
                "x": f64(
                    [
                        1.0,
                        1.6321205588,
                        2.4967852976,
                        10.0,
                        16.3212055883,
                        24.9678529763,
                    ]
                ),
                "y": ["a", "a", "a", "b", "b", "b"],
            },
            indexes=["y"],
            same_sampling_as=evset,
        )
        assertOperatorResult(self, result, expected)

    def test_multiple_features(self):
        evset = event_set(
            timestamps=[1, 2],
            features={
                "a": f64([1.0, 2.0]),
                "b": f64([10.0, 20.0]),
            },
        )

        result = evset.exponential_moving_average(window_length=2.0)

        expected = event_set(
            timestamps=[1, 2],
            features={
                "a": f64([1.0, 1.6321205588]),
                "b": f64([10.0, 16.3212055883]),
            },
            same_sampling_as=evset,
        )
        assertOperatorResult(self, result, expected)

    def test_float32(self):
        evset = event_set(
            timestamps=[1, 2, 3],
            features={"a": f32([1.0, 2.0, 3.0])},
        )

        result = evset.exponential_moving_average(window_length=2.0)

        expected = event_set(
            timestamps=[1, 2, 3],
            features={"a": f32([1.0, 1.6321206, 2.4967852])},
            same_sampling_as=evset,
        )
        assertOperatorResult(self, result, expected)

    def test_window_as_duration(self):
        evset = event_set(
            timestamps=[0, 1, 2, 5, 6],
            features={"a": f64([1.0, 2.0, 3.0, 4.0, 5.0])},
        )

        result = evset.exponential_moving_average(window_length=seconds(2))

        expected = event_set(
            timestamps=[0, 1, 2, 5, 6],
            features={
                "a": f64(
                    [
                        1.0,
                        1.6321205588,
                        2.4967852976,
                        3.9251593472,
                        4.6045882183,
                    ]
                )
            },
            same_sampling_as=evset,
        )
        assertOperatorResult(self, result, expected)

    def test_with_sampling(self):
        evset = event_set(
            timestamps=[0, 1, 2, 5, 6],
            features={"a": f64([1.0, 2.0, 3.0, 4.0, 5.0])},
        )
        sampling = event_set(timestamps=[0.5, 1.0, 3.0, 4.9, 6.0])

        result = evset.exponential_moving_average(
            window_length=2.0, sampling=sampling
        )

        # 0.5: only the event at 0 is in the past. 3.0 and 4.9: only the
        # events up to 2 are in the past.
        expected = event_set(
            timestamps=[0.5, 1.0, 3.0, 4.9, 6.0],
            features={
                "a": f64(
                    [
                        1.0,
                        1.6321205588,
                        2.4967852976,
                        2.4967852976,
                        4.6045882183,
                    ]
                )
            },
            same_sampling_as=sampling,
        )
        assertOperatorResult(self, result, expected)

    def test_with_sampling_before_first_event(self):
        evset = event_set(
            timestamps=[1, 2],
            features={"a": f64([1.0, 2.0])},
        )
        sampling = event_set(timestamps=[-1, 0, 1])

        result = evset.exponential_moving_average(
            window_length=2.0, sampling=sampling
        )

        expected = event_set(
            timestamps=[-1, 0, 1],
            features={"a": f64([nan, nan, 1.0])},
            same_sampling_as=sampling,
        )
        assertOperatorResult(self, result, expected)

    def test_with_sampling_missing_index(self):
        evset = event_set(
            timestamps=[1, 2],
            features={"a": f64([1.0, 2.0]), "y": ["a", "a"]},
            indexes=["y"],
        )
        sampling = event_set(
            timestamps=[1, 2, 1],
            features={"y": ["a", "a", "b"]},
            indexes=["y"],
        )

        result = evset.exponential_moving_average(
            window_length=2.0, sampling=sampling
        )

        expected = event_set(
            timestamps=[1, 2, 1],
            features={
                "a": f64([1.0, 1.6321205588, nan]),
                "y": ["a", "a", "b"],
            },
            indexes=["y"],
            same_sampling_as=sampling,
        )
        assertOperatorResult(self, result, expected)

    def test_with_sampling_missing_input_index(self):
        # Indexes of the input that are not in the sampling are not in the
        # output.
        evset = event_set(
            timestamps=[1, 2, 1, 2],
            features={
                "a": f64([1.0, 2.0, 10.0, 20.0]),
                "y": ["a", "a", "b", "b"],
            },
            indexes=["y"],
        )
        sampling = event_set(
            timestamps=[1, 2],
            features={"y": ["a", "a"]},
            indexes=["y"],
        )

        result = evset.exponential_moving_average(
            window_length=2.0, sampling=sampling
        )

        expected = event_set(
            timestamps=[1, 2],
            features={"a": f64([1.0, 1.6321205588]), "y": ["a", "a"]},
            indexes=["y"],
            same_sampling_as=sampling,
        )
        assertOperatorResult(self, result, expected)

    def test_classical_alpha(self):
        # With a window of N seconds and events every second, the smoothing
        # factor is close to the classical 2 / (N + 1) of a N-period
        # exponential moving average.
        num_events = 5
        window = 100.0
        values = [float(idx) for idx in range(num_events)]
        evset = event_set(
            timestamps=list(range(num_events)),
            features={"a": f64(values)},
        )

        result = evset.exponential_moving_average(window_length=window)

        alpha = 2.0 / (window + 1)
        expected_values = [values[0]]
        for value in values[1:]:
            expected_values.append(
                (1.0 - alpha) * expected_values[-1] + alpha * value
            )

        np.testing.assert_allclose(
            result.data[()].features[0], expected_values, rtol=1e-4
        )

    def test_non_float_input(self):
        evset = event_set(
            timestamps=[1, 2],
            features={"a": i32([1, 2])},
        )

        with self.assertRaisesRegex(
            ValueError, "requires the input EventSet to contain floating"
        ):
            evset.exponential_moving_average(window_length=2.0)

    def test_variable_window_length(self):
        evset = event_set(
            timestamps=[1, 2],
            features={"a": f64([1.0, 2.0])},
        )
        window = event_set(timestamps=[1, 2], features={"w": f64([1.0, 1.0])})

        with self.assertRaisesRegex(
            ValueError, "requires a fixed `window_length`"
        ):
            ExponentialMovingAverageOperator(
                input=evset.node(),
                window_length=window.node(),
            )

    def test_non_positive_window_length(self):
        evset = event_set(
            timestamps=[1, 2],
            features={"a": f64([1.0, 2.0])},
        )

        with self.assertRaisesRegex(ValueError, "strictly positive"):
            evset.exponential_moving_average(window_length=0.0)

    def test_graph_mode(self):
        evset = event_set(
            timestamps=[0, 1, 2],
            features={"a": f64([1.0, 2.0, 3.0])},
        )
        node = evset.node()

        result_node = node.exponential_moving_average(window_length=2.0)
        result = result_node.run({node: evset})

        expected = event_set(
            timestamps=[0, 1, 2],
            features={"a": f64([1.0, 1.6321205588, 2.4967852976])},
            same_sampling_as=evset,
        )
        assertOperatorResult(self, result, expected)


if __name__ == "__main__":
    absltest.main()
