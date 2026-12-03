"""Extract table cells for review; no automatic assertion of financial correctness."""
import json,re
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import pdfplumber

OUT=Path(__file__).resolve().parent

def extract(path):
    meta=json.loads(path.read_text(encoding='utf-8'))
    fields={'roe':[],'cfo':[],'net_profit':[]}
    with pdfplumber.open(path.with_suffix('.pdf')) as pdf:
        for page in pdf.pages[:30]:
            for table in page.find_tables():
                rows=table.extract()
                for row in rows:
                    if not row or row[0] is None:continue
                    label=re.sub(r'\s','',row[0])
                    key=None
                    if '加权平均净资产收益率' in label and '扣除' not in label:key='roe'
                    if '经营活动产生的现金流量净额' in label and '每股' not in label:key='cfo'
                    if re.search(r'归属于(?:上市公司|母公司)(?:普通股)?股东的净利润',label) and '扣除' not in label:key='net_profit'
                    if key is not None:
                        top=max(0,table.bbox[1]-110)
                        context=page.crop((0,top,page.width,table.bbox[1])).extract_text()
                        fields[key].append(dict(page=page.page_number,label=label,cells=row,
                            table_headers=rows[:4],above_table=context,bbox=table.bbox))
            if all(fields.values()):break
    return dict(cutoff=meta['row']['cutoff'],symbol=meta['row']['symbol'],
        source_url=meta['source_url'],source_metadata=path.name,
        status='unreviewed_extracted_cells',fields=fields)

def main():
    result=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for f in as_completed([pool.submit(extract,p) for p in sorted((OUT/'filings').glob('*.json'))]):
            r=f.result();result.append(r)
            print(r['cutoff'],r['symbol'],{k:len(v) for k,v in r['fields'].items()},flush=True)
    (OUT/'original_table_candidates.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Extracted',len(result),'documents; numeric and unit review still required.',flush=True)

if __name__=='__main__':main()
