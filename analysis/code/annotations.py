"""Unpack the pinned .ono and .acc files only into the supplied scratch directory."""
from pathlib import Path
from zipfile import ZipFile
import sys
archive,work=sys.argv[1:]
with ZipFile(archive) as z:
    for lang in ('jp','en'):
        folder='RWCP_SSD_Onomatopoeia_'+lang+'/nospeech/drysrc/'
        candidates=[name for name in z.namelist() if name.endswith('/'+folder)]
        if len(candidates)!=1 or 'f5b652bec9d9efda02df883800b8621b8e9c08a4' not in candidates[0]:
            raise ValueError('Expected the pinned GitHub source archive, with jp and en folders.')
        prefix=candidates[0]
        count=0
        for name in z.namelist():
            if not name.startswith(prefix) or not name.endswith(('.ono','.acc')): continue
            rel=Path(name[len(prefix):])
            if len(rel.parts)!=3 or rel.is_absolute() or '..' in rel.parts:
                raise ValueError('Unexpected archive path')
            out=Path(work)/lang/rel
            out.parent.mkdir(exist_ok=True,parents=True)
            out.write_bytes(z.read(name))
            count+=int(name.endswith('.ono'))
        print(lang,count,flush=True)
        if lang=='jp' and count!=9716: raise ValueError('Unexpected katakana inventory')
