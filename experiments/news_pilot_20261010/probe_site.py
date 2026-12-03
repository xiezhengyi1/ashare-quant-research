import re
from urllib.request import urlopen
from pathlib import Path

root=Path(__file__).resolve().parent
url='https://www.cninfo.com.cn/new/disclosure'
with urlopen(url,timeout=25) as response:
    text=response.read().decode()
(root/'disclosure_page.html').write_text(text,encoding='utf-8')
print('\n'.join(re.findall(r'<script[^>]+src=["\x27]([^"\x27]+)',text)))
