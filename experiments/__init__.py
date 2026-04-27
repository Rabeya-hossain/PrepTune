def run_pipeline_on_dataset(*args, **kwargs):
    from .runner import run_pipeline_on_dataset as _run_pipeline_on_dataset

    return _run_pipeline_on_dataset(*args, **kwargs)

__all__ = ["run_pipeline_on_dataset"]
