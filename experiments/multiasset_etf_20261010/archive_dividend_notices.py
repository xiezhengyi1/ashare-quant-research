"""Archive identified original issuer PDFs and verify labeled cashflow fields."""
import hashlib,json,re,subprocess
from pathlib import Path

OUT=Path(__file__).resolve().parent
SOURCES={
 ('SH510300','2024-01-18'):'https://static.cninfo.com.cn/finalpage/2024-01-11/1218850806.PDF',
 ('SH510300','2025-06-18'):'https://static.cninfo.com.cn/finalpage/2025-06-11/1223837903.PDF',
 ('SH510300','2026-01-19'):'https://pdf.dfcfw.com/pdf/H2_AN202601111816921512_1.pdf',
 ('SH510500','2024-05-17'):'https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-05-10/510500_20240510_LM77.pdf',
 ('SH510500','2025-01-16'):'https://www.sse.com.cn/disclosure/fund/announcement/c/new/2025-01-09/510500_20250109_GIJW.pdf',
 ('SH510500','2026-01-16'):'https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-01-09/510500_20260109_5K7U.pdf',
 ('SH511010','2026-06-25'):'https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-06-22/511010_20260622_0EYP.pdf',
 ('SH511010','2025-12-26'):'https://stockmc.xueqiu.com/202512/511010_20251223_0M89.pdf',
}

def main():
    folder=OUT/'notices';folder.mkdir(exist_ok=True)
    candidates=json.loads((OUT/'distribution_candidates.json').read_text(encoding='utf-8'))
    events={(r['code'],d['ex_date']):d for r in candidates for d in r['dividends']}
    rows=[]
    for key,url in SOURCES.items():
        code,ex=key;event=events[key]
        pdf=folder/f'{code}_{ex}.pdf'
        response=subprocess.run(['curl.exe','--fail','--silent','--show-error','--max-time','30',url],check=True,capture_output=True)
        assert response.stdout.startswith(b'%PDF-')
        with pdf.open('xb') as stream:stream.write(response.stdout)
        subprocess.run(['pdftotext','-layout',str(pdf),str(pdf.with_suffix('.txt'))],check=True,capture_output=True)
        text=re.sub(r'\s+','',pdf.with_suffix('.txt').read_text(encoding='utf-8'))
        assert '基金主代码'+code[2:] in text
        fields={}
        for label,field in [('权益登记日','record_date'),('除息日','ex_date'),('现金红利发放日','payment_date')]:
            match=re.search(label+r'(\d{4})年(\d{1,2})月(\d{1,2})日',text)
            assert match,(key,label)
            found='-'.join([match[1],match[2].zfill(2),match[3].zfill(2)])
            assert found==event[field],(key,label,found,event[field])
            fields[field]=found
        match=re.search(r'本次分红方案[（(]单位[：:]元/10份基金份额[）)]([\d.]+)',text)
        assert match,key
        assert abs(float(match[1])/10-event['per_share'])<1e-10
        fields['per_share']=float(match[1])/10
        row=dict(code=code,**fields,source_url=url,pdf_sha256=hashlib.sha256(response.stdout).hexdigest(),status='issuer_pdf_labeled_fields_matched')
        rows.append(row)
        # Commit per-document evidence so a later network interruption loses no review.
        (folder/f'{code}_{ex}.json').write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
        print(code,ex,'verified',flush=True)
    (OUT/'verified_distribution_notices.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
