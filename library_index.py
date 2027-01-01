"""Build a local, replace-on-success search index. Articles stay in the source files."""
import os,sqlite3,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent/'nonneural-lm'/'data'/'enwiki'
DEFAULT=HERE.parent/'library.sqlite'

def titles(path):
    with path.open('rb') as f:
        data=b''
        offset=0
        while True:
            block=f.read(4*1024*1024)
            data+=block
            end=data.rfind(b'\n = ')+1 if block else len(data)
            if end:
                start=0
                while start<end:
                    nxt=data.find(b'\n = ',start,end)
                    nxt=nxt+1 if nxt!=-1 else end
                    sep=data.find(b' = \n\n',start,min(nxt,start+600))
                    if data.startswith(b' = ',start) and sep>=0:
                        title=data[start+3:sep].decode('utf8')
                        body=sep+5
                        if nxt>body:yield title,offset+body,nxt-body,data[body:min(nxt,body+500)].decode('utf8','ignore')
                    start=nxt
                data=data[end:]
                offset+=end
            if not block:break

def build(root,dest):
    files=sorted(root.glob('shard*.txt'))
    if not files:raise FileNotFoundError(root)
    tmp=dest.with_name(dest.name+'.building')
    if tmp.exists():raise FileExistsError(tmp)
    start=time.monotonic()
    db=sqlite3.connect(tmp)
    db.executescript("""
        pragma journal_mode=off;
        pragma synchronous=off;
        pragma cache_size=-32768;
        create table pages(id integer primary key,title text,source integer,pos integer,size integer);
        create table sources(source integer primary key,filename text,bytes integer);
        create virtual table terms using fts5(title,lead,content='',detail=column);
    """)
    n=0
    for i,path in enumerate(files):
        db.execute('insert into sources values (?,?,?)',(i,path.name,path.stat().st_size))
        for title,pos,size,lead in titles(path):
            n+=1
            db.execute('insert into pages values(?,?,?,?,?)',(n,title,i,pos,size))
            db.execute('insert into terms(rowid,title,lead) values (?,?,?)',(n,title,lead))
            if n%25000==0:
                db.commit()
                print(n,round(time.monotonic()-start,1),flush=True)
        db.commit()
        print(path.name,n,flush=True)
    db.execute('create index bytitle on pages(title collate nocase)')
    db.commit()
    assert n and db.execute('select count(*) from terms').fetchone()[0]==n
    db.close()
    os.replace(tmp,dest)
    print('indexed',n,'bytes',dest.stat().st_size,'seconds',round(time.monotonic()-start,1))

if __name__=='__main__':build(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT,Path(sys.argv[2]) if len(sys.argv)>2 else DEFAULT)
