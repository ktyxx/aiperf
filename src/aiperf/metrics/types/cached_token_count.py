# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from aiperf.common.enums import GenericMetricUnit, MetricFlags
from aiperf.common.exceptions import NoMetricValue
from aiperf.common.models import ParsedResponseRecord
from aiperf.metrics import BaseRecordMetric
from aiperf.metrics.derived_sum_metric import DerivedSumMetric
from aiperf.metrics.metric_dicts import MetricRecordDict


class CachedTokenCountMetric(BaseRecordMetric[int]):
    """
    Post-processor for calculating Cached Token Count metrics from records.

    This is the total number of cached prompt tokens reported by the server for
    one individual record.

    Formula:
        ```
        Cached Token Count = Cached Tokens
        ```
    """

    tag = "cached_token_count"
    header = "Cached Token Count"
    short_header = "Cached Tokens"
    short_header_hide_unit = True
    unit = GenericMetricUnit.TOKENS
    flags = (
        MetricFlags.PRODUCES_TOKENS_ONLY
        | MetricFlags.LARGER_IS_BETTER
        | MetricFlags.SUPPORTS_CACHING
        | MetricFlags.NO_CONSOLE
    )
    required_metrics = None

    def _parse_record(
        self,
        record: ParsedResponseRecord,
        record_metrics: MetricRecordDict,
    ) -> int:
        """
        This method extracts the cached token count from the record and returns it.

        Raises:
            ValueError: If the record does not have a cached token count.
        """
        if record.token_counts is None or record.token_counts.cached is None:
            raise NoMetricValue("Cached token count is missing in the record.")

        return record.token_counts.cached


class TotalCachedTokensMetric(DerivedSumMetric[int, CachedTokenCountMetric]):
    """
    This is the total number of cached prompt tokens reported by the server for
    all records.

    Formula:
        ```
        Total Cached Tokens = Sum(Cached Tokens)
        ```
    """

    tag = "total_cached_tokens"
    header = "Total Cached Tokens"
    short_header = "Total Cached"
    short_header_hide_unit = True
    flags = (
        MetricFlags.PRODUCES_TOKENS_ONLY
        | MetricFlags.LARGER_IS_BETTER
        | MetricFlags.NO_CONSOLE
    )
