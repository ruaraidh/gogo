import json, base64, sys, os
src, dst, imgdir, prefix, title = sys.argv[1:6]
nb = json.load(open(src))
os.makedirs(imgdir, exist_ok=True)
out = []; k = 0
def text(x): return ''.join(x) if isinstance(x, list) else x
for c in nb['cells']:
    s = text(c['source'])
    if c['cell_type'] == 'markdown':
        out.append(s.rstrip() + '\n')
    else:
        out.append('```python\n' + s.rstrip() + '\n```\n')
        for o in c.get('outputs', []):
            if o['output_type'] == 'stream':
                t = text(o['text']).rstrip()
                if t: out.append('```text\n' + t + '\n```\n')
            elif o['output_type'] in ('display_data', 'execute_result'):
                d = o['data']
                if 'image/png' in d:
                    k += 1
                    fn = f'{prefix}_{k:02d}.png'
                    open(os.path.join(imgdir, fn), 'wb').write(base64.b64decode(text(d['image/png'])))
                    out.append(f'![figure {k}](../img/{fn})\n')
                elif 'text/plain' in d:
                    t = text(d['text/plain']).rstrip()
                    if t: out.append('```text\n' + t + '\n```\n')
            elif o['output_type'] == 'error':
                pass
body = '\n'.join(out)
# demote leading "# " title to page title
open(dst, 'w').write(f'<!-- generated from {os.path.basename(src)} by nb2md.py -->\n' + body)
print(dst, k, 'figures')
