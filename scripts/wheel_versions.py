"""Distribution versions expected by the release and installation checks."""

# The vendor wheel and its matching notice must be distributed unchanged.
HYGON_VERSION = "4.8.3+hygon.1.0.0"


def backend_version(vendor, project):
    if vendor == "hygon":
        return HYGON_VERSION
    if vendor not in {"ppu", "musa", "mlu", "ascend"}:
        raise ValueError(f"Unknown wheel vendor: {vendor}")
    return f"4.9.3+{vendor}.{project}"
