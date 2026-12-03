"""Archive distribution/split source pages; candidates still need issuer checks."""
import hashlib
import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path

OUT=Path(__file__).resolve().parent

class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts=[]
    def handle_data(self,s):
        if s.strip():
            self.parts.append(s.strip())

def main():
    reg=json.loads((OUT/'universe.json').read_text(encoding='utf-8'))
    rows=[]
    for fund in reg['funds']:
        code=fund['code'];url=f'https://fundf10.eastmoney.com/fhsp_{code[2:]}.html'
        path=OUT/'raw'/f'distributions_{code[2:]}.html'
        if code!='SH510300':
            content=subprocess.run(['curl.exe','--fail','--silent','--show-error','--max-time','30',url],check=True,capture_output=True).stdout
            with path.open('xb') as stream:stream.write(content)
        parser=Text();parser.feed(path.read_text(encoding='utf-8'))
        text='\n'.join(parser.parts)
        path.with_suffix('.txt').write_text(text,encoding='utf-8')
        section=text.split('拆分详情')[0]
        matches=re.findall(r'(20\d{2})年\n(\d{4}-\d{2}-\d{2})\n(\d{4}-\d{2}-\d{2})\n每10份派现金([\d.]+)元\n(\d{4}-\d{2}-\d{2})',section)
        dividends=[dict(record_date=record,ex_date=ex,per_share=float(amount)/10,payment_date=payment) for year,record,ex,amount,payment in matches if '2024-01-01'<=ex<='2026-10-09']
        splits=re.findall(r'(20\d{2})年\n(\d{4}-\d{2}-\d{2})\n([^\n]+)\n1:([\d.]+)',text.split('拆分详情')[1])
        current_splits=[dict(date=date,type=kind,ratio=float(ratio)) for year,date,kind,ratio in splits if '2024-01-01'<=date<='2026-10-09']
        rows.append(dict(code=code,url=url,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),all_dividend_rows_parsed=len(matches),dividends=dividends,splits=current_splits,issuer_verified=False))
        print(code,'dividends',len(dividends),'splits',len(current_splits),flush=True)
    (OUT/'distribution_candidates.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
