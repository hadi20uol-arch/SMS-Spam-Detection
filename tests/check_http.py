"""Run an HTTP integration smoke test using a temporary localhost port."""
import json
import sys
import threading
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import Handler, CHARTS
from spam_core import ROOT, load_model

def main():
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    server.model=load_model()
    thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    base=f'http://127.0.0.1:{server.server_address[1]}'
    def req(path,payload=None,status=200):
        data=None if payload is None else json.dumps(payload).encode()
        request=Request(base+path,data=data,headers={'Content-Type':'application/json'} if data else {})
        try:
            with urlopen(request,timeout=5) as response:
                assert response.status==status; return response.read()
        except HTTPError as exc:
            assert exc.code==status,(exc.code,status); return exc.read()
    try:
        assert b'SMS Shield' in req('/')
        assert json.loads(req('/api/metrics'))['dataset']['raw_rows']==5572
        assert json.loads(req('/api/predict',{'message':'Claim your free cash prize now!'}))['predictions'][0]['label']=='spam'
        assert json.loads(req('/api/predict',{'message':'Please meet me at university tomorrow.'}))['predictions'][0]['label']=='ham'
        assert len(json.loads(req('/api/bulk',{'csv':(ROOT/'sample_batch.csv').read_text()}))['predictions'])==3
        assert 'error' in json.loads(req('/api/predict',{'message':' '},400))
        assert 'error' in json.loads(req('/api/bulk',{'csv':'bad\nabc'},400))
        for chart in CHARTS: assert req('/charts/'+chart).startswith(b'\x89PNG')
        assert 'error' in json.loads(req('/data/spam.csv',status=404))
        print('PASS: HTML, metrics, spam/ham predictions, batch, invalid input/CSV, six charts, raw data route blocked')
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=3)
if __name__=='__main__': main()
