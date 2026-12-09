# Author: Christian Ricardo Conchari Cabrera (a1504)
import pytest

from fires import report_figures as rf


def test_spanish_number_format():
    assert rf._es(1234.5, 1) == "1.234,5"
    assert rf._es(-0.5, 2) == "$-$0,50"


@pytest.fixture(scope="module")
def table():
    return rf.mae_table()


def test_mae_table_matches_report(table):
    """Mean MAE over h = 1..12 and mean ratio vs naive as printed in the report."""
    mean = table.groupby(["eval_set", "model"], observed=True)[["mae", "mae_ratio_vs_naive"]].mean()
    assert mean.loc[("all", "fourier_arima012_oni"), "mae"] == pytest.approx(4202, abs=0.5)
    assert mean.loc[("all", "fourier_arima012_oni_precip"), "mae_ratio_vs_naive"] == pytest.approx(
        0.507, abs=5e-4)
    assert mean.loc[("excl_2024", "ets_stl"), "mae"] == pytest.approx(3349, abs=0.5)
    assert set(table["model"].astype(str)) == set(rf.MODELS)


def test_error_latex_has_every_model(table):
    tex = rf.error_latex(rf.error_table(table))
    for name in rf.MODELS.values():
        assert name in tex
    assert tex.count("\\begin{tabular}") == tex.count("\\end{tabular}") == 1
