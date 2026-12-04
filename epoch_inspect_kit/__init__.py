from importlib.metadata import version


def kit_version() -> str:
    return version("epoch-inspect-kit")
