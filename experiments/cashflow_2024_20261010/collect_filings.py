"""Archive original CNInfo annual documents published no later than each cutoff."""
import hashlib,json,re,subprocess
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone,timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen

OUT=Path(__file__).resolve().parent
reg=json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
folder=OUT/'filings';folder.mkdir(exist_ok=True)

def post(path,args):
    req=Request('https://www.cninfo.com.cn'+path,data=urlencode(args).encode(),
        headers={'User-Agent':'Mozilla/5.0','Referer':'https://www.cninfo.com.cn/'})
    with urlopen(req,timeout=25) as response:return json.load(response)

def collect(row):
    code=row['symbol'][:6];cutoff=row['cutoff'];year=int(cutoff[:4])-1
    base=folder/f'{cutoff}_{code}'
    if base.with_suffix('.json').exists():return 'already archived '+base.name
    lookup=post('/new/information/topSearch/query',{'keyWord':code,'maxNum':10})
    match=[r for r in lookup if r['code']==code]
    assert len(match)==1,(code,lookup)
    org=match[0]['orgId']
    args=dict(stock=code+','+org,tabName='fulltext',pageSize=100,pageNum=1,
        column='sse' if row['symbol'].endswith('.SH') else 'szse',category='category_ndbg_szsh',
        seDate=f'{year+1}-01-01~{cutoff}',isHLtitle='false')
    response=post('/new/hisAnnouncement/query',args)
    assert not response['hasMore'],code
    announcements=response['announcements']
    candidates=[]
    for a in announcements:
        title=re.sub(r'<[^>]+>|\s','',a['announcementTitle'])
        date=datetime.fromtimestamp(a['announcementTime']/1000,timezone(timedelta(hours=8))).date().isoformat()
        if a['secCode']==code and re.search(str(year)+r'年?年度报告(?:全文|摘要)?(?:[（(].*[）)])?$',title) and '英文' not in title and date<=cutoff:
            candidates.append(a)
    assert candidates,(code,[(a['announcementTitle'],a['adjunctUrl']) for a in announcements])
    latest=max(a['announcementTime'] for a in candidates)
    same_day=[a for a in candidates if a['announcementTime']==latest]
    selected=sorted(same_day,key=lambda a:('摘要' not in a['announcementTitle'],a['adjunctSize']))[0]
    url='https://static.cninfo.com.cn/'+selected['adjunctUrl']
    with urlopen(url,timeout=30) as response:content=response.read()
    assert content.startswith(b'%PDF-'),url
    pdf=base.with_suffix('.pdf');pdf.write_bytes(content)
    subprocess.run(['pdftotext','-layout',str(pdf),str(base.with_suffix('.txt'))],check=True,capture_output=True)
    result=dict(row=row,lookup=match[0],query=args,all_candidates=candidates,selected=selected,
        source_url=url,pdf_sha256=hashlib.sha256(content).hexdigest(),captured_at=datetime.now(timezone.utc).isoformat(),
        status='original_source_archived_pending_numeric_extraction')
    with base.with_suffix('.json').open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    return base.name

failures=[]
with ThreadPoolExecutor(max_workers=3) as pool:
    tasks={pool.submit(collect,r):r for r in reg['rows']}
    for future in as_completed(tasks):
        try:print(future.result(),flush=True)
        except Exception as error:
            failure=dict(row=tasks[future],error=repr(error));failures.append(failure)
            print(json.dumps(failure),flush=True)
(OUT/'filing_collection_failures.json').write_text(json.dumps(failures,indent=2),encoding='utf-8')
print('completed',len(tasks)-len(failures),'failed',len(failures),flush=True)
