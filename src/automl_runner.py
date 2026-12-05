"""Run genuine AutoViML searches and retain their full execution evidence."""
from pathlib import Path
import contextlib
import os
import json
import numpy as np
import pandas as pd

def run_autoviml(train, test, label, flag, output):
    from autoviml.Auto_ViML import Auto_ViML
    output=Path(output).resolve()
    run_dir=output/label
    run_dir.mkdir(parents=True,exist_ok=True)
    previous=Path.cwd()
    print(f'Running {label}: {len(train)} training rows, {len(test)} holdout rows',flush=True)
    try:
        os.chdir(run_dir)
        with (run_dir/'execution.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            model, features, train_modified, test_modified=Auto_ViML(
                train.copy(),target='target',test=test.copy(),sample_submission='',
                hyper_param='RS',feature_reduction=True,scoring_parameter='neg_mean_absolute_error',
                Boosting_Flag=flag,KMeans_Featurizer=False,Add_Poly=0,Stacking_Flag=False,
                Binning_Flag=False,Imbalanced_Flag=False,verbose=0)
        # AutoViML returns the model's own predictions after its internal transformations.
        candidates=[c for c in test_modified.columns if c == 'target_predictions']
        if not candidates:
            raise RuntimeError(f'Expected target_predictions, got {test_modified.columns.tolist()}')
        predictions=test_modified[candidates[0]].to_numpy()
        if len(predictions)!=len(test) or not np.isfinite(predictions).all():
            raise RuntimeError('Prediction length or finiteness check failed')
        (run_dir/'model_info.json').write_text(json.dumps({'model_class':type(model).__name__,
            'selected_features':list(features),'boosting_flag':flag,'train_rows':len(train),
            'test_rows':len(test),'parameters':str(model.get_params())},indent=2,default=str))
        print(f'Completed {label}: {type(model).__name__}, {len(features)} selected features',flush=True)
        return predictions
    finally:
        os.chdir(previous)
