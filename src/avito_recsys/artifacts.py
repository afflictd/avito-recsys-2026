"""Run metadata and strict submission writing."""
import json
import subprocess
from pathlib import Path
from .metrics import validate_predictions

def code_revision():
    try:
        return subprocess.check_output(['git','rev-parse','HEAD'], cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,timeout=5).decode().strip()
    except (OSError,subprocess.SubprocessError):
        return None

def write_json(path,payload):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+chr(10))

def write_submission(predictions,sample_submission,output):
    import polars as pl
    predictions=validate_predictions(predictions)
    template=(pl.read_parquet(sample_submission) if isinstance(sample_submission,(str,Path))
        else sample_submission).select('feed_id','item_id')
    keys=['feed_id','item_id']
    if template.height!=predictions.height or template.null_count().to_numpy().any():
        raise ValueError('Submission and template must have matching non-null keys')
    if any(not template.schema[key].is_integer() for key in keys):
        raise ValueError('Template keys must be integers')
    if template.select(pl.struct(keys).n_unique()).item()!=template.height:
        raise ValueError('Duplicate template keys')
    result=template.join(predictions,on=keys,how='left',validate='1:1').with_columns(
        pl.col('feed_id','item_id').cast(pl.Int32,strict=True),
        pl.col('score').cast(pl.Float32,strict=True))
    validate_predictions(result)
    output=Path(output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite submission: {output}')
    output.parent.mkdir(parents=True,exist_ok=True)
    result.write_parquet(output,compression='zstd')
    return {'path':str(output),'rows':result.height,'code_revision':code_revision()}
