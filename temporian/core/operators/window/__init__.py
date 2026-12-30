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

"""Window operators."""

# pylint: disable=unused-import
# pylint: disable=line-too-long
# fmt: off

from temporian.core.operators.window.simple_moving_average import simple_moving_average
from temporian.core.operators.window.exponential_moving_average import exponential_moving_average
from temporian.core.operators.window.moving_standard_deviation import moving_standard_deviation
from temporian.core.operators.window.moving_sum import cumsum
from temporian.core.operators.window.moving_sum import moving_sum
from temporian.core.operators.window.moving_count import moving_count
from temporian.core.operators.window.moving_min import moving_min
from temporian.core.operators.window.moving_max import moving_max
from temporian.core.operators.window.moving_product import cumprod
from temporian.core.operators.window.moving_product import moving_product
