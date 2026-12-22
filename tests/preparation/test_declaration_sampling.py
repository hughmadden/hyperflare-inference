# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Recipe sampling defaults and request admission validation for explicit greedy temperature."""

import math

import pytest

from ignition.components.sampling import RequestAdmission
from ignition.declaration import SamplingDefaults, SamplingRange


def test_sampling_defaults_accept_zero_temperature_with_optional_range():
    greedy = SamplingDefaults(temperature=0.0, top_p=0.95, top_k=20)
    assert greedy.temperature == 0.0
    assert greedy.ranges == {}

    ranged = SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        ranges={"temperature": SamplingRange(0.0, 2.0)},
    )
    assert ranged.ranges["temperature"].min == 0.0
    assert ranged.ranges["temperature"].max == 2.0

    greedy_range = SamplingDefaults(
        temperature=0.0,
        top_p=0.95,
        top_k=20,
        ranges={"temperature": SamplingRange(0.0, 1.0)},
    )
    assert greedy_range.ranges["temperature"].min == 0.0


@pytest.mark.parametrize(
    "temperature",
    [-0.1, -0.0, math.nan, math.inf, -math.inf, 2.0**-127, 1e-45],
)
def test_sampling_defaults_reject_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="invalid recipe sampling defaults"):
        SamplingDefaults(temperature=temperature, top_p=0.95, top_k=20)


@pytest.mark.parametrize("field", ["top_p", "repetition_penalty"])
def test_sampling_defaults_still_reject_positive_subnormal_other_parameters(field):
    kwargs = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    kwargs[field] = 2.0**-127
    with pytest.raises(ValueError, match="invalid recipe sampling defaults"):
        SamplingDefaults(**kwargs)


@pytest.mark.parametrize("bounds", [(-0.1, 2.0), (2.0**-127, 2.0), (0.0, math.inf)])
def test_sampling_temperature_range_bounds_reject_invalid_values(bounds):
    with pytest.raises(ValueError):
        SamplingDefaults(
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            ranges={"temperature": SamplingRange(*bounds)},
        )


@pytest.mark.parametrize("temperature", [0.0, 1.0, 2.0**-126])
def test_request_admission_accepts_greedy_zero_temperature(temperature):
    admission = RequestAdmission(generation=1, seed=0, temperature=temperature)
    admission.validate(128)
    assert admission.temperature == temperature


@pytest.mark.parametrize("temperature", [-0.1, -0.0])
def test_request_admission_rejects_negative_temperature(temperature):
    with pytest.raises(ValueError, match="require temperature >= 0"):
        RequestAdmission(generation=1, seed=0, temperature=temperature).validate(128)


@pytest.mark.parametrize("temperature", [math.nan, math.inf, -math.inf])
def test_request_admission_rejects_nonfinite_temperature(temperature):
    with pytest.raises(ValueError, match="temperature must be finite FP32"):
        RequestAdmission(generation=1, seed=0, temperature=temperature).validate(128)


@pytest.mark.parametrize("temperature", [1e-40, 2.0**-127])
def test_request_admission_rejects_positive_subnormal_temperature(temperature):
    with pytest.raises(ValueError, match="temperature must be zero or a positive normal FP32 value"):
        RequestAdmission(generation=1, seed=0, temperature=temperature).validate(128)
