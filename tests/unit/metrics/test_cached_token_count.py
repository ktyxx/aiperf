# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from aiperf.common.enums import MetricFlags
from aiperf.common.exceptions import NoMetricValue
from aiperf.metrics.metric_dicts import MetricRecordDict, MetricResultsDict
from aiperf.metrics.types.cached_token_count import (
    CachedTokenCountMetric,
    TotalCachedTokensMetric,
)
from tests.unit.metrics.conftest import (
    create_metric_array,
    create_record,
    run_simple_metrics_pipeline,
)


class TestCachedTokenCountMetric:
    def test_cached_token_count_basic(self):
        """Test basic cached token count extraction"""
        record = create_record(output_tokens_per_response=10)
        record.token_counts.cached = 3200

        metric = CachedTokenCountMetric()
        result = metric.parse_record(record, MetricRecordDict())
        assert result == 3200

    def test_cached_token_count_zero(self):
        """Test handling of zero cached tokens"""
        record = create_record(output_tokens_per_response=10)
        record.token_counts.cached = 0

        metric = CachedTokenCountMetric()
        result = metric.parse_record(record, MetricRecordDict())
        assert result == 0

    def test_cached_token_count_none(self):
        """Test handling of None cached tokens raises error"""
        record = create_record(output_tokens_per_response=10)
        record.token_counts.cached = None

        metric = CachedTokenCountMetric()
        with pytest.raises(NoMetricValue):
            metric.parse_record(record, MetricRecordDict())

    def test_cached_token_count_multiple_records(self):
        """Test processing multiple records with different cached token counts"""
        records = []
        cached_counts = [3200, 0, 4800]
        for count in cached_counts:
            record = create_record(output_tokens_per_response=20)
            record.token_counts.cached = count
            records.append(record)

        metric_results = run_simple_metrics_pipeline(
            records,
            CachedTokenCountMetric.tag,
        )
        assert metric_results[CachedTokenCountMetric.tag] == cached_counts

    def test_cached_token_count_metadata(self):
        """Test that CachedTokenCountMetric has correct metadata"""
        assert CachedTokenCountMetric.has_flags(MetricFlags.PRODUCES_TOKENS_ONLY)
        assert CachedTokenCountMetric.has_flags(MetricFlags.SUPPORTS_CACHING)
        assert CachedTokenCountMetric.has_flags(MetricFlags.NO_CONSOLE)
        assert CachedTokenCountMetric.missing_flags(MetricFlags.INTERNAL)


class TestTotalCachedTokensMetric:
    @pytest.mark.parametrize(
        "values, expected_sum",
        [
            ([3200, 4800, 1600], 9600),
            ([3200], 3200),
            ([], 0),
            ([0], 0),
            ([0, 0, 0], 0),
        ],
    )
    def test_sum_calculation(self, values, expected_sum):
        """Test that TotalCachedTokensMetric correctly sums all cached token counts"""
        metric = TotalCachedTokensMetric()
        metric_results = MetricResultsDict()
        metric_results[CachedTokenCountMetric.tag] = create_metric_array(values)

        result = metric.derive_value(metric_results)
        assert result == expected_sum

    def test_metric_metadata(self):
        """Test that TotalCachedTokensMetric has correct metadata and does not inherit SUPPORTS_CACHING"""
        assert TotalCachedTokensMetric.tag == "total_cached_tokens"
        assert TotalCachedTokensMetric.has_flags(MetricFlags.PRODUCES_TOKENS_ONLY)
        assert TotalCachedTokensMetric.has_flags(MetricFlags.NO_CONSOLE)
        assert TotalCachedTokensMetric.missing_flags(MetricFlags.SUPPORTS_CACHING)
        assert TotalCachedTokensMetric.missing_flags(MetricFlags.INTERNAL)
