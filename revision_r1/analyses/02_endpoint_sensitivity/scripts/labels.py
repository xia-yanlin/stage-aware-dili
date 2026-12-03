from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
import sys
sys.path.insert(0, str(REPO_ROOT / "revision_r1"))
from raw_inputs import raw_data_dir

from common import *
import xml.etree.ElementTree as ET
from zipfile import ZipFile

def workbook():
    with ZipFile(raw_data_dir("data/raw/dili_labels/dilirank/2.0/original/DILIrank_2.0.xlsx") / "data/raw/dili_labels/dilirank/2.0/original/DILIrank_2.0.xlsx") as z:
        strings=[''.join(si.itertext()) for si in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        versions={}
        for v,sheet in [(2,1),(1,2)]:
            rows=ET.fromstring(z.read(f'xl/worksheets/sheet{sheet}.xml')).findall('.//{*}row')
            labels={}
            for row in rows[2:]:
                cells={c.get('r').rstrip('0123456789'):strings[int(c.find('{*}v').text)] for c in row if c.get('t')=='s'}
                if 'A' not in cells: continue
                label=cells['E'].lower().strip().removeprefix('v').replace(' ','-').split('-')[0]
                assert label in NAMES and cells['A'] not in labels,(cells,label)
                labels[cells['A']]=label
            versions[v]=labels
    return versions

def main():
    gate()
    versions=workbook()
    allrows=[]
    counts=[]
    for cohort,expected in [('source',[209,175,428]),('target',[98,118,48])]:
        d=load(cohort+'_feature_matrix')
        for ident,row in d.iterrows():
            ids=row.ltkb_ids.split('|')
            v2={versions[2][i] for i in ids}
            assert len(v2)==1 and row.label_v2.split('-')[0] in v2
            label=v2.pop()
            assert row.state==min(2,NAMES.index(label))
            old={versions[1][i] for i in ids if i in versions[1]}
            if cohort=='source':
                assert len(old)==1 and row.label_v1.split('-')[0] in old,(ids,old,row.label_v1)
            allrows.append([cohort,ident,row.ltkb_ids,next(iter(old),None),label])
        n=d.label_v2.str.split('-').str[0].value_counts()
        assert [n['no'],n['ambiguous'],n['less']+n['most']]==expected
        counts.append(dict(cohort=cohort,**n.to_dict(),established=expected[-1],total=len(d)))
    a=pd.DataFrame(allrows,columns=['cohort',ID,'ltkb_ids','v1','v2'])
    assert a[ID].is_unique
    a.to_csv(OUT/'label_audit.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'label_counts.csv',index=False)
    s=a[a.cohort=='source']
    pd.crosstab(s.v1,s.v2).reindex(index=NAMES,columns=NAMES,fill_value=0).to_csv(OUT/'label_version_crosstab.csv')
    level={n:min(i,2) for i,n in enumerate(NAMES)}
    change=np.sign(s.v2.map(level)-s.v1.map(level))
    pd.DataFrame([{n:int((change==i).sum()) for i,n in [(-1,'down'),(0,'unchanged'),(1,'up')]}]).to_csv(OUT/'label_version_changes.csv',index=False)

if __name__=='__main__':
    main()
