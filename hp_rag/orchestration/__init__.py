"""Protected application assembly and runtime composition."""

# Keep this initializer import-light to avoid constructing provider graphs while
# callers load configuration or a single architectural boundary.
__all__: list[str] = []
