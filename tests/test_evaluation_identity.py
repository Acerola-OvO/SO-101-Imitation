"""New source identities cannot silently reuse historical validation reports."""
import copy
import hashlib
import importlib
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest

from tests.test_evaluate_diffusion_heldout import validation_fixture as dp_validation
from tests.test_evaluate_smolvla import validation_fixture as smol_validation

ROOT=Path(__file__).resolve().parents[1]
COMMON={'artifacts.py','dataset_contract.py','metrics.py','splits.py'}
FAMILIES={'dp':{'evaluate_diffusion.py','evaluate_diffusion_heldout.py'},
          'smolvla':{'evaluate_diffusion.py','evaluate_smolvla.py'}}


class EvaluationIdentityTests(unittest.TestCase):
    def artifacts(self):
        module=importlib.import_module('src.drawer_edge_pipeline.artifacts')
        self.assertTrue(hasattr(module,'evaluation_identity'),'Versioned evaluation identity is missing')
        return module

    def test_identity_covers_shared_modules_and_family_evaluators(self):
        module=self.artifacts()
        for family,files in FAMILIES.items():
            identity=module.evaluation_identity(family)
            self.assertEqual(identity['id'],f'so101-drawer-edge/{family}-offline-v2')
            self.assertEqual(set(identity['source_sha256']),COMMON|files)
            for name,digest in identity['source_sha256'].items():
                self.assertEqual(digest,hashlib.sha256((ROOT/'src/drawer_edge_pipeline'/name).read_bytes()).hexdigest())

    def test_every_dependency_change_invalidates_frozen_validation_even_if_both_reports_match(self):
        original=self.artifacts()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for name in COMMON|set.union(*FAMILIES.values()):
                path=root/name
                if name=='artifacts.py':shutil.copy2(original.__file__,path)
                else:path.write_text(f'# synthetic source: {name}\n')
            spec=importlib.util.spec_from_file_location('fixture_artifacts',root/'artifacts.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            for family,files in FAMILIES.items():
                for name in COMMON|files:
                    with self.subTest(family=family,changed=name):
                        identity=module.evaluation_identity(family)
                        validation={'protocol':{'evaluation_identity':copy.deepcopy(identity)}}
                        protocol={'evaluation_identity':copy.deepcopy(identity)}
                        module.require_evaluation_identity(validation,protocol,family)
                        path=root/name;before=path.read_bytes();path.write_bytes(before+b'# changed\n')
                        try:
                            with self.assertRaisesRegex(ValueError,'identity|v2'):
                                module.require_evaluation_identity(validation,protocol,family)
                        finally:path.write_bytes(before)

    def test_dp_historical_validation_cannot_drive_new_final_test(self):
        from src.drawer_edge_pipeline import evaluate_diffusion_heldout as evaluator
        report=dp_validation()
        winner=evaluator.choose_validation_winner(report)
        self.assertEqual(winner['step'],50000)
        with self.assertRaisesRegex(ValueError,'identity|v2'):
            evaluator.validate_test_contract(report,copy.deepcopy(report['protocol']),winner['model_sha256'])

    def test_smol_historical_validation_cannot_drive_new_final_test(self):
        from src.drawer_edge_pipeline import evaluate_smolvla as evaluator
        report=smol_validation()
        with self.assertRaisesRegex(ValueError,'identity|v2'):
            evaluator.validate_test_contract(report,copy.deepcopy(report['protocol']))

    def test_current_identity_allows_contract_checks_then_detects_stale_missing_and_cross_family(self):
        module=self.artifacts()
        for family,fixture in [('dp',dp_validation),('smolvla',smol_validation)]:
            evaluator=importlib.import_module('src.drawer_edge_pipeline.evaluate_diffusion_heldout' if family=='dp'
                                              else 'src.drawer_edge_pipeline.evaluate_smolvla')
            report=fixture();report['protocol']['evaluation_identity']=module.evaluation_identity(family)
            winner=evaluator.choose_validation_winner(report)
            def check(candidate,protocol):
                args=(candidate,protocol,winner['model_sha256']) if family=='dp' else (candidate,protocol)
                evaluator.validate_test_contract(*args)
            check(report,copy.deepcopy(report['protocol']))
            for mutation in ['missing','stale','cross_family','test_changed','validation_changed']:
                altered=copy.deepcopy(report);protocol=copy.deepcopy(report['protocol'])
                if mutation=='missing':del altered['protocol']['evaluation_identity']
                elif mutation=='stale':
                    altered['protocol']['evaluation_identity']['id']='legacy-v1'
                    protocol['evaluation_identity']['id']='legacy-v1'
                elif mutation=='cross_family':
                    identity=module.evaluation_identity('smolvla' if family=='dp' else 'dp')
                    altered['protocol']['evaluation_identity']=identity;protocol['evaluation_identity']=copy.deepcopy(identity)
                elif mutation=='test_changed':protocol['evaluation_identity']['source_sha256']['metrics.py']='0'*64
                else:altered['protocol']['evaluation_identity']['source_sha256']['metrics.py']='0'*64
                with self.subTest(family=family,mutation=mutation),self.assertRaisesRegex(ValueError,'identity|v2'):
                    check(altered,protocol)
