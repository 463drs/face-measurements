import pytest

from scripts.prepare_columbia import NameInfo, focal_length_px, parse_filename, parse_glasses_list


@pytest.mark.parametrize("name, expected", [
    ("0001_2m_0P_0V_0H.jpg", NameInfo("0001", 0, 0, 0)),
    ("0056_2m_-30P_10V_-15H.jpg", NameInfo("0056", -30, 10, -15)),
    ("0023_2m_15P_-10V_5H.jpg", NameInfo("0023", 15, -10, 5)),
])
def test_parse_filename(name, expected):
    assert parse_filename(name) == expected


@pytest.mark.parametrize("name", [
    "0001_2m_0P_0V_0H.JPG",
    "0001_2m_0P_0V_0H.jpeg",
    "001_2m_0P_0V_0H.jpg",
    "0001_3m_0P_0V_0H.jpg",
    "0001_2m_0P_0V.jpg",
    "0001_2m_+5P_0V_0H.jpg",
    "0001_2m_0.5P_0V_0H.jpg",
    "x0001_2m_0P_0V_0H.jpg",
    "0001_2m_0P_0V_0H.jpg.bak",
])
def test_parse_filename_rejects_invalid(name):
    with pytest.raises(ValueError):
        parse_filename(name)


def test_focal_length_px():
    # 25.4 px/inch is 1 px/mm, so focal_px equals focal_mm.
    assert focal_length_px(85.0, 25.4, 2) == pytest.approx(85.0)
    # Canon EOS 5D Mark II style values from the dataset's EXIF.
    assert focal_length_px(85.0, 5728.176795580111, 2) == pytest.approx(85.0 * 5728.176795580111 / 25.4)
    assert focal_length_px(85.0, 5728.176795580111, 2) == pytest.approx(19169.1, abs=0.1)


@pytest.mark.parametrize("unit", [1, 3, 4, 5])
def test_focal_length_px_requires_inches(unit):
    with pytest.raises(ValueError, match="inches"):
        focal_length_px(85.0, 5728.0, unit)


def test_parse_glasses_list():
    text = "# header comment\n\n0012\n  0007  \n0031  # thick frames\n\n# 0040 commented out\n0012\n"
    assert parse_glasses_list(text) == {"0007", "0012", "0031"}


def test_parse_glasses_list_empty():
    assert parse_glasses_list("") == set()
    assert parse_glasses_list("# only a header\n\n") == set()


@pytest.mark.parametrize("bad", ["12", "00012", "abcd", "0012 0013", "0012,"])
def test_parse_glasses_list_rejects_bad_ids(bad):
    with pytest.raises(ValueError, match="line 2"):
        parse_glasses_list(f"# header\n{bad}\n")
