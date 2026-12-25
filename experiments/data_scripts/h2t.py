import re,sys
sys.stdout.reconfigure(encoding='utf-8')
b=open(sys.argv[1],'rb').read()
for enc in ['utf-8-sig','cp932']:
  try: t=b.decode(enc);break
  except: pass
t=re.sub(r'<script.*?</script>|<style.*?</style>','',t,flags=re.S)
t=re.sub(r'<a [^>]*href="([^"]*)"[^>]*>',r' [\1] ',t)
t=re.sub(r'<[^>]+>',' ',t);t=re.sub(r'\s+',' ',t)
n=int(sys.argv[2]) if len(sys.argv)>2 else 6000
print(t[:n])
