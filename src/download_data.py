"""Fetch the original public Kaggle CSV files and record SHA-256 hashes."""
from pathlib import Path
import hashlib, io, json, zipfile
import requests

root=Path(__file__).resolve().parents[1]
folder=root/'data'; folder.mkdir(exist_ok=True)
datasets={
 'dgomonov/new-york-city-airbnb-open-data':['AB_NYC_2019.csv'],
 'sumanthvrao/daily-climate-time-series-data':['DailyDelhiClimateTrain.csv','DailyDelhiClimateTest.csv']}
manifest={}
for dataset, names in datasets.items():
    response=requests.get('https://www.kaggle.com/api/v1/datasets/download/'+dataset,timeout=120)
    response.raise_for_status()
    archive=zipfile.ZipFile(io.BytesIO(response.content))
    for name in names:
        data=archive.read(name); (folder/name).write_bytes(data)
        manifest[name]={'source':'https://www.kaggle.com/datasets/'+dataset,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
(folder/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
