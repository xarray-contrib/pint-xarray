import numpy as np
import pandas as pd
import pytest
import xarray as xr
from xarray.core.indexes import IndexSelResult, PandasIndex, PandasMultiIndex

from pint_xarray import unit_registry as ureg
from pint_xarray.index import PintIndex
from pint_xarray.tests.utils import assert_identical


def indexer_equal(first, second):
    if type(first) is not type(second):
        return False

    if isinstance(first, np.ndarray):
        return np.all(first == second)
    else:
        return first == second


@pytest.mark.parametrize(
    "base_index",
    [
        PandasIndex(pd.Index([1, 2, 3]), dim="x"),
        PandasIndex(pd.Index([0.1, 0.2, 0.3]), dim="x"),
        PandasIndex(pd.Index([1j, 2j, 3j]), dim="y"),
    ],
)
@pytest.mark.parametrize("units", [ureg.Unit("m"), ureg.Unit("s")])
def test_init(base_index, units):
    index = PintIndex(index=base_index, units={base_index.dim: units})

    assert index.index.equals(base_index)
    assert index.units == {base_index.dim: units}


def test_init_error():
    base_index = PandasIndex(pd.Index([1, 2, 3]), dim="x")

    with pytest.raises(TypeError, match="dict of coordinate names to units"):
        PintIndex(index=base_index, units=ureg.Unit("s"))


def test_replace():
    old_index = PandasIndex([1, 2, 3], dim="x")
    new_index = PandasIndex([0.1, 0.2, 0.3], dim="x")

    old = PintIndex(index=old_index, units={"x": ureg.Unit("m")})
    new = old._replace(new_index)

    assert new.index.equals(new_index)
    assert new.units == old.units
    # no mutation
    assert old.index.equals(old_index)


@pytest.mark.parametrize(
    ["wrapped_index", "units", "expected"],
    (
        pytest.param(
            PandasIndex(pd.Index([1, 2, 3]), dim="x"),
            {"x": ureg.Unit("m")},
            {"x": xr.Variable("x", ureg.Quantity([1, 2, 3], "m"))},
        ),
        pytest.param(
            PandasIndex(pd.Index([1j, 2j, 3j]), dim="y"),
            {"y": ureg.Unit("ms")},
            {"y": xr.Variable("y", ureg.Quantity([1j, 2j, 3j], "ms"))},
        ),
    ),
)
def test_create_variables(wrapped_index, units, expected):
    index = PintIndex(index=wrapped_index, units=units)

    actual = index.create_variables()

    assert list(actual.keys()) == list(expected.keys())
    assert all([actual[k].equals(expected[k]) for k in expected.keys()])


@pytest.mark.parametrize(
    ["labels", "expected"],
    (
        ({"x": ureg.Quantity(1, "m")}, IndexSelResult(dim_indexers={"x": 0})),
        ({"x": ureg.Quantity(3000, "mm")}, IndexSelResult(dim_indexers={"x": 2})),
        ({"x": ureg.Quantity(0.002, "km")}, IndexSelResult(dim_indexers={"x": 1})),
        (
            {"x": ureg.Quantity([0.002, 0.004], "km")},
            IndexSelResult(dim_indexers={"x": np.array([1, 3])}),
        ),
        (
            {"x": slice(ureg.Quantity(2, "m"), ureg.Quantity(3000, "mm"))},
            IndexSelResult(dim_indexers={"x": slice(1, 3)}),
        ),
    ),
)
def test_sel(labels, expected):
    index = PintIndex(
        index=PandasIndex(pd.Index([1, 2, 3, 4]), dim="x"), units={"x": ureg.Unit("m")}
    )

    actual = index.sel(labels)

    assert isinstance(actual, IndexSelResult)
    assert list(actual.dim_indexers.keys()) == list(expected.dim_indexers.keys())
    assert all(
        [
            indexer_equal(actual.dim_indexers[k], expected.dim_indexers[k])
            for k in expected.dim_indexers.keys()
        ]
    )


@pytest.mark.parametrize(
    ["labels", "expected"],
    (
        (
            {"x": ureg.Quantity(1.1, "m")},
            IndexSelResult(dim_indexers={"x": np.array(0)}),
        ),
        (
            {"x": ureg.Quantity(3100, "mm")},
            IndexSelResult(dim_indexers={"x": np.array(2)}),
        ),
        (
            {"x": ureg.Quantity(0.0021, "km")},
            IndexSelResult(dim_indexers={"x": np.array(1)}),
        ),
        (
            {"x": ureg.Quantity([0.0021, 0.0041], "km")},
            IndexSelResult(dim_indexers={"x": np.array([1, 3])}),
        ),
    ),
)
def test_sel_nearest(labels, expected):
    index = PintIndex(
        index=PandasIndex(pd.Index([1, 2, 3, 4]), dim="x"), units={"x": ureg.Unit("m")}
    )

    actual = index.sel(labels, method="nearest")

    assert isinstance(actual, IndexSelResult)
    assert actual.dim_indexers.keys() == expected.dim_indexers.keys()
    assert all(
        indexer_equal(actual.dim_indexers[k], expected.dim_indexers[k])
        for k in expected.dim_indexers.keys()
    )


def test_sel_multiindex_preserves_index_and_units():
    midx = pd.MultiIndex.from_product([[1, 2], [10, 20]], names=["a", "b"])
    wrapped = PandasMultiIndex(midx, dim="x")
    index = PintIndex(
        index=wrapped,
        units={"x": None, "a": ureg.Unit("m"), "b": ureg.Unit("s")},
    )

    actual = index.sel({"a": ureg.Quantity(100, "cm")})

    assert isinstance(actual, IndexSelResult)
    assert actual.drop_coords == ["x"]
    assert actual.drop_indexes == ["a"]
    assert actual.rename_dims == {"x": "b"}

    assert list(actual.indexes.keys()) == ["b"]
    expected_index = PintIndex(
        index=PandasIndex(pd.Index([10, 20], name="b"), dim="b"),
        units={"b": ureg.Unit("s")},
    )
    assert isinstance(actual.indexes["b"], PintIndex)
    assert actual.indexes["b"].equals(expected_index)

    assert set(actual.variables.keys()) == {"a", "b"}
    assert actual.variables["b"].equals(xr.Variable("b", ureg.Quantity([10, 20], "s")))
    assert actual.variables["a"].equals(xr.Variable((), ureg.Quantity(1.0, "m")))


def test_sel_multiindex_three_levels_shares_pint_index():
    midx = pd.MultiIndex.from_product(
        [[1, 2], [10, 20], [100, 200]], names=["a", "b", "c"]
    )
    wrapped = PandasMultiIndex(midx, dim="x")
    index = PintIndex(
        index=wrapped,
        units={
            "x": None,
            "a": ureg.Unit("m"),
            "b": ureg.Unit("s"),
            "c": ureg.Unit("kg"),
        },
    )

    actual = index.sel({"a": ureg.Quantity(100, "cm")})

    assert set(actual.indexes.keys()) == {"x", "b", "c"}
    remaining_index = actual.indexes["x"]
    assert isinstance(remaining_index, PintIndex)
    assert isinstance(remaining_index.index, PandasMultiIndex)
    assert actual.indexes["b"] is remaining_index
    assert actual.indexes["c"] is remaining_index
    assert remaining_index.units == {
        "x": None,
        "b": ureg.Unit("s"),
        "c": ureg.Unit("kg"),
    }

    assert actual.variables["a"].equals(xr.Variable((), ureg.Quantity(1.0, "m")))
    assert actual.variables["b"].equals(
        xr.Variable("x", ureg.Quantity([10, 10, 20, 20], "s"))
    )
    assert actual.variables["c"].equals(
        xr.Variable("x", ureg.Quantity([100, 200, 100, 200], "kg"))
    )
    assert not isinstance(actual.variables["x"].data, ureg.Quantity)


def test_sel_multiindex_partial_units():
    midx = pd.MultiIndex.from_product([[1, 2], [10, 20]], names=["a", "b"])
    wrapped = PandasMultiIndex(midx, dim="x")
    index = PintIndex(
        index=wrapped,
        units={"x": None, "a": ureg.Unit("m"), "b": None},
    )

    # Selecting the quantified level leaves an unquantified PandasIndex
    actual_unquantified = index.sel({"a": ureg.Quantity(100, "cm")})
    assert isinstance(actual_unquantified.indexes["b"], PandasIndex)
    assert not isinstance(actual_unquantified.indexes["b"], PintIndex)
    assert not isinstance(actual_unquantified.variables["b"].data, ureg.Quantity)
    assert actual_unquantified.variables["a"].equals(
        xr.Variable((), ureg.Quantity(1.0, "m"))
    )

    # Selecting the unquantified level leaves a quantified PintIndex
    actual_quantified = index.sel({"b": 10})
    assert isinstance(actual_quantified.indexes["a"], PintIndex)
    assert actual_quantified.indexes["a"].units == {"a": ureg.Unit("m")}
    assert actual_quantified.variables["a"].equals(
        xr.Variable("a", ureg.Quantity([1, 2], "m"))
    )
    assert not isinstance(actual_quantified.variables["b"].data, ureg.Quantity)


def test_sel_multiindex_dataset_roundtrip():
    midx = pd.MultiIndex.from_product(
        [[1, 2], [10, 20], [100, 200]], names=["a", "b", "c"]
    )
    ds = xr.Dataset(
        {"data": ("x", np.arange(8))},
        coords=xr.Coordinates.from_pandas_multiindex(midx, "x"),
    ).pint.quantify(data="K", a="m", b="s", c="kg")

    selected = ds.sel(a=ureg.Quantity(100, "cm")).sel(b=ureg.Quantity(20_000, "ms"))

    expected = xr.Dataset(
        {"data": ("c", [2, 3])},
        coords={
            "c": ("c", [100, 200]),
            "a": ((), 1.0),
            "b": ((), 20.0),
        },
    ).pint.quantify(data="K", a="m", b="s", c="kg")

    assert isinstance(selected.xindexes["c"], PintIndex)
    assert_identical(selected, expected)

    dropped = ds.sel(a=ureg.Quantity(100, "cm"), drop=True).sel(
        b=ureg.Quantity(20_000, "ms"), drop=True
    )
    assert isinstance(dropped.xindexes["c"], PintIndex)
    assert_identical(dropped, expected.drop_vars(["a", "b"]))


@pytest.mark.parametrize(
    "indexers",
    ({"y": 0}, {"y": [1, 2]}, {"y": slice(0, None, 2)}, {"y": xr.Variable("y", [1])}),
)
def test_isel(indexers):
    wrapped_index = PandasIndex(pd.Index([1, 2, 3, 4]), dim="y")
    index = PintIndex(index=wrapped_index, units={"y": ureg.Unit("s")})

    actual = index.isel(indexers)

    wrapped_ = wrapped_index.isel(indexers)
    if wrapped_ is not None:
        expected = PintIndex(
            index=wrapped_index.isel(indexers), units={"y": ureg.Unit("s")}
        )
    else:
        expected = None

    assert (actual is None and expected is None) or actual.equals(expected)


@pytest.mark.parametrize(
    ["other", "expected"],
    (
        (
            PintIndex(
                index=PandasIndex(pd.Index([1, 2, 3, 4]), dim="x"),
                units={"x": ureg.Unit("cm")},
            ),
            True,
        ),
        (PandasIndex(pd.Index([1, 2, 3, 4]), dim="x"), False),
        (
            PintIndex(
                index=PandasIndex(pd.Index([1, 2, 3, 4]), dim="x"),
                units={"x": ureg.Unit("m")},
            ),
            False,
        ),
        (
            PintIndex(
                index=PandasIndex(pd.Index([1, 2, 3, 4]), dim="y"),
                units={"y": ureg.Unit("cm")},
            ),
            False,
        ),
        (
            PintIndex(
                index=PandasIndex(pd.Index([1, 3, 3, 4]), dim="x"),
                units={"x": ureg.Unit("cm")},
            ),
            False,
        ),
    ),
)
def test_equals(other, expected):
    index = PintIndex(
        index=PandasIndex(pd.Index([1, 2, 3, 4]), dim="x"), units={"x": ureg.Unit("cm")}
    )

    actual = index.equals(other)

    assert actual == expected


@pytest.mark.filterwarnings("error")
def test_align_equals_warning():
    index1 = PintIndex(
        index=PandasIndex(pd.Index([1, 2]), dim="x"),
        units={"x": ureg.Unit("m")},
    )
    index2 = PintIndex(
        index=PandasIndex(pd.Index([0, 1, 2]), dim="y"),
        units={"y": ureg.Unit("m")},
    )

    ds = xr.Dataset(
        {"a": (["y", "x"], [[-1, 1], [0, 2], [1, 3]])},
        coords=xr.Coordinates(
            {"x": [1, 2], "y": [0, 1, 2]}, indexes={"x": index1, "y": index2}
        ),
    )

    # trigger comparison
    ds["a"] * ds["x"] * ds["y"]


@pytest.mark.parametrize(
    ["shifts", "expected_index"],
    (
        ({"x": 0}, PandasIndex(pd.Index([-2, -1, 0, 1, 2]), dim="x")),
        ({"x": 1}, PandasIndex(pd.Index([2, -2, -1, 0, 1]), dim="x")),
        ({"x": 2}, PandasIndex(pd.Index([1, 2, -2, -1, 0]), dim="x")),
        ({"x": -1}, PandasIndex(pd.Index([-1, 0, 1, 2, -2]), dim="x")),
        ({"x": -2}, PandasIndex(pd.Index([0, 1, 2, -2, -1]), dim="x")),
    ),
)
def test_roll(shifts, expected_index):
    index = PintIndex(
        index=PandasIndex(pd.Index([-2, -1, 0, 1, 2]), dim="x"),
        units={"x": ureg.Unit("m")},
    )

    actual = index.roll(shifts)
    expected = index._replace(expected_index)

    assert actual.equals(expected)


@pytest.mark.parametrize("dims_dict", ({"y": "x"}, {"y": "z"}))
@pytest.mark.parametrize("name_dict", ({"y2": "y3"}, {"y2": "y1"}))
def test_rename(name_dict, dims_dict):
    wrapped_index = PandasIndex(pd.Index([1, 2], name="y2"), dim="y")
    index = PintIndex(index=wrapped_index, units={"y2": ureg.Unit("m")})

    actual = index.rename(name_dict, dims_dict)
    expected = PintIndex(
        index=wrapped_index.rename(name_dict, dims_dict),
        units={name_dict["y2"]: ureg.Unit("m")},
    )

    assert actual.equals(expected)


@pytest.mark.parametrize("indexer", ([0], slice(0, 2)))
def test_getitem(indexer):
    wrapped_index = PandasIndex(pd.Index([1, 2], name="y2"), dim="y")
    index = PintIndex(index=wrapped_index, units={"y": ureg.Unit("m")})

    actual = index[indexer]
    expected = PintIndex(index=wrapped_index[indexer], units=index.units)

    assert actual.equals(expected)


@pytest.mark.parametrize("wrapped_index", (PandasIndex(pd.Index([1, 2]), dim="x"),))
def test_repr_inline(wrapped_index):
    index = PintIndex(index=wrapped_index, units={"x": ureg.Unit("m")})

    # TODO: parametrize
    actual = index._repr_inline_(90)

    assert "PintIndex" in actual
    assert wrapped_index.__class__.__name__ in actual
    assert "units" in actual


@pytest.mark.parametrize("wrapped_index", (PandasIndex(pd.Index([1, 2]), dim="x"),))
def test_repr(wrapped_index):
    index = PintIndex(index=wrapped_index, units={"x": ureg.Unit("m")})

    # TODO: parametrize
    actual = repr(index)

    assert "<PintIndex" in actual
    assert "'x': 'm'" in actual
    assert wrapped_index.__class__.__name__ in actual
