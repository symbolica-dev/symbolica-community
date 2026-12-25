"""Prepare the same pinned dependencies for source installs as for CI wheels."""

from functools import wraps

import maturin

from . import prepare


def prepared(hook):
    @wraps(hook)
    def run(*args, **kwargs):
        prepare.main()
        return hook(*args, **kwargs)

    return run


get_requires_for_build_wheel = maturin.get_requires_for_build_wheel
get_requires_for_build_editable = maturin.get_requires_for_build_editable
get_requires_for_build_sdist = maturin.get_requires_for_build_sdist
prepare_metadata_for_build_wheel = prepared(maturin.prepare_metadata_for_build_wheel)
prepare_metadata_for_build_editable = prepared(maturin.prepare_metadata_for_build_editable)
build_wheel = prepared(maturin.build_wheel)
build_editable = prepared(maturin.build_editable)
build_sdist = prepared(maturin.build_sdist)
