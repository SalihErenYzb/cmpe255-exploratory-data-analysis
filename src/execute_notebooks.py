from pathlib import Path
import os, sys
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
root=Path(__file__).resolve().parents[1]
for name in sys.argv[1:]:
    path=root/'notebooks'/name
    nb=nbformat.read(path,as_version=4)
    client=NotebookClient(nb,timeout=3600,kernel_name='python3',resources={'metadata':{'path':str(root)}})
    try:
        client.execute()
    finally:
        nbformat.write(nb,path)
        html,_=HTMLExporter().from_notebook_node(nb)
        path.with_suffix('.html').write_text(html)
    print('EXECUTED',name,flush=True)
