import os
import datetime
import pytest
from simulatr.apsimx import ApsimXFile, ApsimXEngine


_available_crops = ApsimXFile.available_crops([
    "cereal",
    # Errors may be due to missing "Models.Soils.SoilCrop, Models"
    # Some of the remaining models have multiple SoilCrop entries for
    # other crops or "Models.Soils.InitialWater, Models" and
    # "Models.Soils.Sample, Models" instead
    # "legume",  # Error about LL below air dry value
    # "oilseed",  # Error about water initial value exceeding saturation
    # "cover",  # Error about the graph
    # "root",  # Error about water initial value exceeding saturation
])
# Sorghum gives an error about conversion to PMF
_remove = ["Wheat", "Sorghum"]
for k in _remove:
    if k in _available_crops:
        _available_crops.remove(k)


class TestApsimX:
    r"""Test class for ensuring that apsimx is producing consistent
    results."""

    @pytest.fixture(scope="class", params=([
        ({
            "crop_name": k.title(),
            # "start_time": datetime.datetime(year=1991, month=1, day=1),
            # "end_time": datetime.datetime(year=1991, month=11, day=5),
            # "latitude": 40.1164,
            # "longitude": -88.2434,
        }, False)
        for k in _available_crops
    ] + [
        ("SimpleWheat.apsimx", None),
        ("SimpleWheatUnmanaged.apsimx", None),
        ({"crop_name": "Wheat"},
         "SimpleWheatUnmanaged.Report.csv.expected"),
        ({
            "crop_name": "Wheat",
            "sow_at_start": True,
            "harvest_at_end": True,
          },
         "SimpleWheatScheduledSowHarvest.Report.csv.expected"),
        ({"crop_name": "Wheat", "weed_name": "Oats",
          "weed_variety": "Drummond"},
         "WheatOatsWeed.Report.csv.expected"),
        ("SimpleWheatUnmanagedChampaign.apsimx", None),
        ({
            "crop_name": "Wheat",
            "start_time": datetime.datetime(year=1991, month=1, day=1),
            "end_time": datetime.datetime(year=1991, month=11, day=5),
            "latitude": 40.1164,
            "longitude": -88.2434,
            "dont_fetch_soil": True,
          },
         "SimpleWheatUnmanagedChampaign.Report.csv.expected"),
        ({
            "crop_name": "Wheat",
            "start_time": datetime.datetime(year=1991, month=1, day=1),
            "end_time": datetime.datetime(year=1991, month=11, day=5),
            "latitude": 40.1164,
            "longitude": -88.2434,
            "soil_src": "soilmat_data",
          },
         "SimpleWheatUnmanagedChampaignSoilMat.Report.csv.expected"),
        ({
            "crop_name": "Wheat",
            "start_time": datetime.datetime(year=1991, month=1, day=1),
            "end_time": datetime.datetime(year=1991, month=11, day=5),
            "latitude": 40.1164,
            "longitude": -88.2434,
            "soil_src": "isric_soilgrids_data",
          },
         "SimpleWheatUnmanagedChampaignSoilGrids.Report.csv.expected"),
    ]), ids=([
        f"{k.lower()}-generated-nocheck" for k in _available_crops
    ] + [
        "wheat", "wheat-unmanaged", "wheat-generated",
        "wheat-generated-scheduled",
        "wheat-weed-generated",
        "wheat-unmanaged-champaign",
        "wheat-generated-champaign",
        "wheat-generated-champaign-soilmat",
        "wheat-generated-champaign-soilgrids",
    ]))
    @classmethod
    def parameters(cls, request):
        return request.param

    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def using_test_data(cls, data_dir, alternate_data_dir):
        with alternate_data_dir(data_dir,
                                skip_keys=["HUMERIS"],
                                download_disabled=True):
            yield

    @pytest.fixture(scope="class")
    @classmethod
    def input_generated(cls, parameters):
        return isinstance(parameters[0], dict)

    @pytest.fixture(scope="class")
    @classmethod
    def input_file(cls, data_dir, parameters):
        if isinstance(parameters[0], str):
            out = os.path.join(data_dir, parameters[0])
            assert os.path.isfile(out)
            return out
        assert isinstance(parameters[0], dict)
        crop_name = parameters[0]['crop_name']
        weed_name = parameters[0].get("weed_name", "")
        kws = {k: v for k, v in parameters[0].items() if k != "crop_name"}
        if "latitude" not in kws or kws.get("dont_fetch_soil", False):
            out = os.path.join(
                data_dir, f"{crop_name}{weed_name}Generated.apsimx")
        else:
            out = os.path.join(
                data_dir, f"{crop_name}{weed_name}GeneratedSoil.apsimx")
        assert not os.path.isfile(out)
        fout = ApsimXEngine.INPUT_FILE_TYPE.from_crop_name(
            crop_name, dst=out, **kws)
        fout.write()
        fout.generated = False  # Prevent cleanup on fout deletion
        assert os.path.isfile(out)
        return out

    @pytest.fixture(scope="class")
    @classmethod
    def output_file(cls, input_file):
        return os.path.splitext(input_file)[0] + ".Report.csv"

    @pytest.fixture(scope="class")
    @classmethod
    def expected_file(cls, data_dir, parameters, output_file,
                      create_missing_data):
        if parameters[1]:
            out = os.path.join(data_dir, parameters[1])
        elif parameters[1] is False:
            return False
        else:
            out = output_file + ".expected"
        if not create_missing_data:
            assert os.path.isfile(out)
        return out

    @pytest.fixture(scope="class")
    @classmethod
    def products(cls, input_file, output_file, input_generated):
        out = [output_file]
        if input_generated:
            out.append(input_file)
        for ext in [".db", ".db-shm", ".db-wal"]:
            out.append(os.path.splitext(input_file)[0] + ext)
        return out

    @pytest.fixture(scope="class")
    @classmethod
    def compare_reports(cls):
        import numpy as np
        import pandas as pd

        def _compare_reports(factual, fexpected):
            actual = pd.read_csv(factual)
            expected = pd.read_csv(fexpected)
            # rtol = 0.4 (Grain number)
            # atol = 0.002 (LAI)
            try:
                pd.testing.assert_frame_equal(
                    actual, expected, check_exact=False,
                    rtol=0.01)
            except AssertionError:
                if all(actual.columns == expected.columns):
                    print(expected.columns)
                    for x in expected.columns:
                        if ((pd.api.types.is_string_dtype(expected[x])
                             or expected[x].dtype == np.dtype("O"))):
                            continue
                        adiff = (expected[x] - actual[x]).abs()
                        abs_expected = expected[x].abs()
                        rdiff = (adiff / expected[x])[abs_expected > 0]
                        print(f"{x}: adiff = {max(adiff)}, rdiff = "
                              f"{max(rdiff.dropna())}")
                raise

        return _compare_reports

    def test_run(self, input_file, expected_file, output_file,
                 compare_reports, products, create_missing_data):
        try:
            process = ApsimXEngine.start_direct_subprocess(
                input_file,
                csv=True,
            )
            process.wait(10)
            assert os.path.isfile(output_file)
            if expected_file:
                if create_missing_data:
                    create_missing_data(output_file, expected_file)
                compare_reports(output_file, expected_file)
        finally:
            for x in products:
                if os.path.isfile(x):
                    os.remove(x)
