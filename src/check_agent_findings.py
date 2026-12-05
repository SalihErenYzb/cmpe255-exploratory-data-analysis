"""Independent reference counts for verifying Part 2; this is not an agent run."""
from pathlib import Path
import json
import pandas as pd
root=Path(__file__).resolve().parents[1]
a=pd.read_csv(root/'data'/'AB_NYC_2019.csv')
c=pd.read_csv(root/'data'/'DailyDelhiClimateTrain.csv')
report={
 'status':'Independent deterministic reference checks; Gemini execution is still required.',
 'airbnb':{'rows':len(a),'duplicates':int(a.duplicated().sum()),'nonpositive_prices':int(a.price.le(0).sum()),'missing':a.isna().sum().to_dict()},
 'climate':{'rows':len(c),'duplicates':int(c.duplicated().sum()),'duplicate_dates':int(c.date.duplicated().sum()),'pressure_outside_900_1100':int((~c.meanpressure.between(900,1100)).sum()),'missing':c.isna().sum().to_dict()}}
(root/'artifacts'/'agent_reference_checks.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
