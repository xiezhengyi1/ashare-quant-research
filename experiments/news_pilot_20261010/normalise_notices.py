import json,hashlib,subprocess
from datetime import datetime,timezone,timedelta
from pathlib import Path

OUT=Path(__file__).resolve().parent
SHANGHAI=timezone(timedelta(hours=8))

def local_date(timestamp_ms):
    return datetime.fromtimestamp(timestamp_ms/1000,SHANGHAI).date().isoformat()

def main():
    doc=json.loads((OUT/'cninfo_notice_probe.json').read_text(encoding='utf-8'))
    folder=OUT/'notices';folder.mkdir()
    rows=[]
    for item in doc['payload']['announcements']:
        date=local_date(item['announcementTime'])
        assert item['secCode']=='000938' and item['adjunctUrl'].split('/')[1]==date
        url='https://static.cninfo.com.cn/'+item['adjunctUrl']
        body=subprocess.check_output(['curl.exe','-fLsS','--max-time','30',url]);assert body.startswith(b'%PDF')
        path=folder/(item['announcementId']+'.pdf');path.write_bytes(body)
        subprocess.run(['pdftotext','-layout',str(path),str(path.with_suffix('.txt'))],check=True,capture_output=True)
        rows.append(dict(symbol='000938.SZ',announcement_id=item['announcementId'],title=item['announcementTitle'],source_reported_date=date,source_timestamp_ms=item['announcementTime'],source_timezone='Asia/Shanghai',timestamp_precision='date_only',url=url,sha256=hashlib.sha256(body).hexdigest(),captured_at=doc['captured_at'],classification_status='original_document_archived_pending_review',feature_admitted=False))
    (OUT/'notice_candidates.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Archived',len(rows),'original notices. Shanghai dates verified against source URL; all remain excluded from trading features.')

if __name__=='__main__':main()
