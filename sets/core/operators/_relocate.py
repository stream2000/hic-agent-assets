"""Hand a private implementation's delivery folder over to the action that called it."""
import shutil
from pathlib import Path


def relocate(ctx, result, old, new):
    """result/<old>/ becomes result/<new>/, and the step's files follow."""
    source, target = ctx.staging / 'result' / old, ctx.staging / 'result' / new
    source.rename(target)
    result.files = {slot: target / Path(path).relative_to(source) if Path(path).is_relative_to(source) else path
                    for slot, path in result.files.items()}
    return result


def drop(ctx, *paths):
    """Remove tables (parquet and its tsv) or folders the private implementation wrote but this action does not deliver."""
    for path in map(Path, paths):
        if path.is_dir():
            shutil.rmtree(path)
            continue
        for twin in (path, path.with_suffix('.tsv')):
            twin.unlink(missing_ok=True)
