from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import pandas as pd

from tools import export_dashboard


class DashboardMetricTests(TestCase):
    def test_quantile_crps_equals_mae_for_deterministic_forecast(self):
        actual = np.array([3.0, 1.0])
        quantiles = np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]])
        result = export_dashboard.quantile_crps(actual, quantiles, [0.1, 0.5, 0.9])
        np.testing.assert_allclose(result, [1.0, 1.0])

    def test_mase_scale_uses_train_split_only(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'data.parquet'
            pd.DataFrame({
                'timestamp': pd.date_range('2025-01-01', periods=6, freq='D'),
                'market': ['A'] * 6,
                'price': [1.0, 2.0, 3.0, 4.0, 5.0, 1000.0],
            }).to_parquet(source)
            ds = SimpleNamespace(
                raw={'source': {'path': 'data.parquet', 'format': 'parquet'}},
                schema={'timestamp_column': 'timestamp'}, series_id_columns=['market'],
                targets=['price'], seasonal_period=2, freq='D', timezone='UTC',
                split=lambda name: (pd.Timestamp('2025-01-01'), pd.Timestamp('2025-01-05')),
            )
            with patch.object(export_dashboard, 'ROOT', root):
                self.assertEqual(export_dashboard.training_mase_scales(ds), {'A::price': 2.0})


if __name__ == '__main__':
    main()
