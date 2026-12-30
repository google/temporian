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

"""Exponential moving average operator class and public API function
definition."""

from typing import Optional

from temporian.core import operator_lib
from temporian.core.compilation import compile
from temporian.core.data.duration import Duration
from temporian.core.data.duration_utils import normalize_duration
from temporian.core.data.dtype import DType
from temporian.core.data.node import (
    EventSetNode,
    create_node_new_features_existing_sampling,
)
from temporian.core.data.schema import FeatureSchema
from temporian.core.operators.base import Operator
from temporian.core.typing import EventSetOrNode
from temporian.proto import core_pb2 as pb
from temporian.utils.typecheck import typecheck


class ExponentialMovingAverageOperator(Operator):
    """Operator to compute the exponential moving average."""

    def __init__(
        self,
        input: EventSetNode,
        window_length: Duration,
        sampling: Optional[EventSetNode] = None,
    ):
        super().__init__()

        if isinstance(window_length, EventSetNode):
            raise ValueError(
                "exponential_moving_average requires a fixed `window_length`,"
                " i.e. a duration. Got an EventSet."
            )

        self._window_length = normalize_duration(window_length)
        self.add_attribute("window_length", self._window_length)
        self.add_input("input", input)

        if sampling is not None:
            input.schema.check_compatible_index(sampling.schema)
            self.add_input("sampling", sampling)
            effective_sampling_node = sampling
        else:
            effective_sampling_node = input

        self._has_sampling = sampling is not None

        self.add_output(
            "output",
            create_node_new_features_existing_sampling(
                features=[
                    FeatureSchema(
                        name=feature.name,
                        dtype=self._get_feature_dtype(feature),
                    )
                    for feature in input.schema.features
                ],
                sampling_node=effective_sampling_node,
                creator=self,
            ),
        )

        self.check()

    @staticmethod
    def _get_feature_dtype(feature: FeatureSchema) -> DType:
        if not feature.dtype.is_float:
            raise ValueError(
                "exponential_moving_average requires the input EventSet to"
                " contain floating point features only, but received feature"
                f" {feature.name!r} with type {feature.dtype}. Note: You can"
                " cast features e.g. `.cast(tp.float32)`"
            )
        return (
            DType.FLOAT32 if feature.dtype == DType.FLOAT32 else DType.FLOAT64
        )

    @property
    def window_length(self) -> float:
        return self._window_length

    @property
    def has_sampling(self) -> bool:
        return self._has_sampling

    @classmethod
    def build_op_definition(cls) -> pb.OperatorDef:
        return pb.OperatorDef(
            key="EXPONENTIAL_MOVING_AVERAGE",
            attributes=[
                pb.OperatorDef.Attribute(
                    key="window_length",
                    type=pb.OperatorDef.Attribute.Type.FLOAT_64,
                )
            ],
            inputs=[
                pb.OperatorDef.Input(key="input"),
                pb.OperatorDef.Input(key="sampling", is_optional=True),
            ],
            outputs=[pb.OperatorDef.Output(key="output")],
        )


operator_lib.register_operator(ExponentialMovingAverageOperator)


@typecheck
@compile
def exponential_moving_average(
    input: EventSetOrNode,
    window_length: Duration,
    sampling: Optional[EventSetOrNode] = None,
) -> EventSetOrNode:
    assert isinstance(input, EventSetNode)
    if sampling is not None:
        assert isinstance(sampling, EventSetNode)

    return ExponentialMovingAverageOperator(
        input=input,
        window_length=window_length,
        sampling=sampling,
    ).outputs["output"]
