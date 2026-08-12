from pathlib import Path


def project_root(script_file: str) -> Path:
    """
    Locate the project root from a script in scripts/.

    Resolve from the calling script rather than from this module: mlmc itself
    may be installed into site-packages, in which case a path derived from this
    file would point inside the installed package. The scripts are always run
    from a checkout, so they are the reliable anchor. Resolving this way also
    means a script writes to the same place no matter which working directory
    it is called from.

    Parameters:
    script_file (str): The __file__ of a script in scripts/.

    Returns:
    Path: The project root directory.
    """
    return Path(script_file).resolve().parents[1]
