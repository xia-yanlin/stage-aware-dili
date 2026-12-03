from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
import sys
sys.path.insert(0, str(REPO_ROOT / "revision_r1"))
from raw_inputs import raw_data_dir

import posixpath
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from scipy.stats import rankdata

from common import *

XML = {'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


def s6_rows():
    path = raw_data_dir() / "Supplementary_Tables.xlsx"
    sheet_name = 'Table S6 Processing'
    with ZipFile(path) as archive:
        book = ET.fromstring(archive.read('xl/workbook.xml'))
        sheet = next(s for s in book.findall('.//s:sheet',XML) if s.get('name')==sheet_name)
        rel = sheet.attrib[f'{{{REL}}}id']
        relationships = ET.fromstring(archive.read('xl/_rels/workbook.xml.rels'))
        target_path = next(node.attrib['Target'] for node in relationships if node.attrib['Id']==rel)
        member = target_path.lstrip('/') if target_path.startswith('/') else posixpath.join('xl',target_path)
        shared = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            shared = [''.join(t.text or '' for t in item.findall('.//s:t',XML))
                      for item in ET.fromstring(archive.read('xl/sharedStrings.xml'))]
        sheet_data = ET.fromstring(archive.read(member))
    records = {}
    for row in sheet_data.findall('.//s:row',XML):
        record = {}
        for cell in row.findall('s:c',XML):
            value = cell.findtext('s:v', namespaces=XML)
            if cell.get('t')=='s':
                value = shared[int(value)]
            if cell.get('t')=='inlineStr':
                value = ''.join(t.text or '' for t in cell.findall('.//s:t',XML))
            record[cell.attrib['r'].rstrip('0123456789')] = value
        if record.get('A','').isdigit():
            records[record['B']] = {name:int(record[col]) for name,col in [('source','D'),('target','E')]
                                   if record.get(col,'').isdigit()}
    return sheet_name, records


def check_manuscript():
    path = raw_data_dir() / "Manuscript_EN.tex"
    lines = path.read_text(encoding='utf-8').splitlines()
    flow = next(line for line in lines if line.startswith('Of the 1,028 development candidates,'))
    assert '812 had at least 20 cases' in flow and 'Of the 294 target-cohort candidates' in flow
    assert '12, 18, and 264' in flow
    methods = next(line for line in lines if line.startswith('The same case may be updated'))
    assert 'within each cutoff, retained the case version with the latest FDA receipt date' in methods
    model = next(line for line in lines if line.startswith('Final three-class CatBoost &'))
    model_fields = [value.strip() for value in model.split('&')]
    frozen = pd.read_csv(OUT/'expanded_target_sensitivity.csv').set_index('metric').frozen_estimate
    assert model_fields[1] == f'{frozen.rps:.3f}'
    assert model_fields[3].split('/')[0] == f'{frozen.conditional_auroc:.3f}'
    assert int(model_fields[4]) == frozen.top40_hits and int(model_fields[5].split()[0]) == frozen['k0.5']
    return dict(file=path.name, eligibility_flow_line=lines.index(flow)+1,
                case_version_description_line=lines.index(methods)+1,
                locked_performance_table_line=lines.index(model)+1, published_point_estimates_match=True)


def performance_crosscheck():
    full = pd.read_csv(OUT/'expanded_target_predictions.csv')
    output = pd.read_csv(OUT/'expanded_target_sensitivity.csv').set_index('metric')
    for name, df in [('frozen',full.loc[~full.added]),('expanded',full)]:
        p = df[PROB].to_numpy()
        y = df.state.to_numpy()
        errors = np.square(p[:,0]-(y==0)) + np.square(1-p[:,2]-(y<=1))
        hits = df.state.eq(2).cumsum().to_numpy()
        n2 = int(hits[-1])
        score_data = df.loc[df.state.ge(1)]
        r = rankdata(score_data[PROB[2]]/(score_data[PROB[1]]+score_data[PROB[2]]))
        established = score_data.state.eq(2).to_numpy()
        auc = (r[established].sum()-n2*(n2+1)/2)/(n2*(len(r)-n2))
        expected = [errors.mean()/2,auc,hits[39],hits[39]/40,hits[39]/n2,np.argmax(hits>=(n2+1)//2)+1]
        np.testing.assert_allclose(expected,output[f'{name}_estimate'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(output.expanded_estimate-output.frozen_estimate,output.difference,rtol=0,atol=1e-12)
    assert output.loc['rps','difference_lower95'] < 0 < output.loc['rps','difference_upper95']
    assert full.expanded_rank.tolist() == list(range(1,len(full)+1))


def main():
    require_gate()
    sums = json.loads((OUT/'audit_summary.json').read_text(encoding='utf-8'))
    sheet, s6 = s6_rows()
    proof = {}
    for name,cfg in SPEC['cohorts'].items():
        compare = pd.read_csv(OUT/f'count_comparison_{name}.csv')
        assert compare[ID].is_unique and len(compare)==cfg['candidates']
        assert compare.locked_member.sum()==cfg['locked_members']
        assert compare.original_replay_minus_frozen.eq(0).all()
        assert compare.s6_replay_minus_frozen_final.dropna().eq(0).all()
        assert compare.strict_minus_final.dropna().eq(0).all()
        assert compare.strict_minus_wp4_cached.dropna().eq(0).all()
        rows = {
            'Prior mapped drug–case rows':sums['cohorts'][name]['s6_replay_mapping']['copied_original_exact'],
            'Recovered drug–case rows':sums['cohorts'][name]['s6_replay_mapping']['recovered_asof_version'],
            'Final drug–case rows':int(compare.final_model_cases.sum()),
            'Fixed cohort members':int(compare.locked_member.sum()),
        }
        assert all(s6[k][name]==n for k,n in rows.items())
        proof[name] = dict(s6_rows_match=rows,cutoff=cfg['cutoff'],
            zero_original_candidates=int(compare.original_eligibility_cases.eq(0).sum()),
            zero_original_crossers=int((compare.original_eligibility_cases.eq(0)&compare.strict_threshold_status.eq('up')).sum()),
            original_1_to_19=int(compare.original_eligibility_cases.between(1,19).sum()),
            original_1_to_19_changed=int((compare.original_eligibility_cases.between(1,19)&compare.strict_minus_original.ne(0)).sum()),
            net_increase_outside_locked_members=int(compare.loc[~compare.locked_member,'strict_minus_original'].sum()))
    d = pd.read_csv(OUT/'discrepancy_causes.csv')
    t = pd.read_csv(OUT/'count_comparison_target.csv').set_index(ID)
    n = d.assign(net=lambda a:a.direction*a.affected_case_count).groupby(ID).net.sum().reindex(t.index,fill_value=0)
    np.testing.assert_array_equal(n,t.strict_minus_original)
    assert set(d.cause)=={'global_latest_after_cutoff'} and d.example_global_latest_quarter.gt(SPEC['cohorts']['target']['cutoff']).all()
    assert d.loc[d.prod_ai_blank.eq(1),'raw_prod_ai'].isna().all()
    methods = d.groupby(['method','prod_ai_blank']).agg(case_drug_rows=('affected_case_count','sum'), drugs=(ID,'nunique')).reset_index()
    cross = pd.read_csv(OUT/'threshold_crossers.csv')
    s = pd.read_csv(OUT/'expanded_target_predictions.csv')
    assert set(s.loc[s.added,ID])==set(cross.loc[cross.cohort.eq('target')&cross.strict_threshold_status.eq('up'),ID])
    performance_crosscheck()
    write_json(OUT/'verification.json',dict(
        checks_pass=True,
        manuscript=check_manuscript(),
        supplementary_sheet=sheet,
        native_models_used=len(SPEC['model']['artifacts']),
        cohort_checks=proof,
        changed_case_mapping_methods=methods.to_dict('records'),
        blank_prod_ai_product_alias_rows=int(d.loc[d.method.str.contains('drugsatfda_product_alias'), 'affected_case_count'].sum()),
        salt_resolved_prod_ai_rows=int(d.loc[d.method.str.contains('salt'), 'affected_case_count'].sum()),
        source_locators=dict(eligibility=['build_source_identity_and_faers_panel.py:182–256,306–355,391–470',
             'build_target_identity_and_faers_panel.py:116–190'],
             snapshot='build_snapshot_panels.py:91–101,121–174,206–299,466–533',
             feature='build_feature_matrices.py:25,171–235',
             reactions='repair_target_reactions.py:161–239',
             identity='faers_drug_identity.py:178–192,226–293,296–360'),
        spec_changes=[]))


if __name__=='__main__':
    main()
