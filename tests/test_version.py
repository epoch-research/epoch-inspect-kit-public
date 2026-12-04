import re

from epoch_inspect_kit import kit_version


def test_kit_version_is_a_version_number() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", kit_version())
