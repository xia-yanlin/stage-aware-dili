"""Read-only replay of the pure aggregate feature builder at frozen cutoffs."""
from common import *
import sys,importlib.util

def main():
    path=DATA.parent/'scripts/build_feature_matrices.py'
    spec=importlib.util.spec_from_file_location('wp3_feature_check',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.OUTPUT=DATA # build() reads only; never call module.main().
    prior=json.loads((DATA/'feature_matrix_manifest.json').read_text())['source_smoothing_prior']
    result={}
    for name in ['source','target']:
        rebuilt,blocks=module.build(name,prior);frozen=pd.read_parquet(DATA/f'{name}_feature_matrix.parquet')
        pd.testing.assert_frame_equal(rebuilt,frozen,check_exact=False,rtol=1e-12,atol=1e-12)
        cols=SPEC['feature_sets']['F0']['included'];result[name]={'n':len(rebuilt),'features':len(cols),'max_abs_difference':float(np.max(np.abs(rebuilt[cols].to_numpy()-frozen[cols].to_numpy()))),'pass':True}
    savejson(result,'feature_builder_verification.json');print(result)

if __name__=='__main__':main()
