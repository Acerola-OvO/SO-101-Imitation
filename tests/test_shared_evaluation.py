"""Behavioral compatibility for shared helpers; synthetic data, no real policy."""
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def shared(name):
    path = ROOT/'src/drawer_edge_pipeline'/f'{name}.py'
    if not path.is_file():
        raise AssertionError(f'Shared module missing: {name}')
    return importlib.import_module(f'src.drawer_edge_pipeline.{name}')


class SharedMetricsTests(unittest.TestCase):
    def test_all_action_pair_metrics_match_hand_calculation_through_old_imports(self):
        modules = [shared('metrics'), importlib.import_module('src.drawer_edge_pipeline.evaluate_diffusion'),
                   importlib.import_module('src.drawer_edge_pipeline.evaluate_smolvla')]
        expected = {'valid_action_pairs':3, 'normalized_mae':.3,
                    'per_joint_mae':{'joint':3., 'gripper.pos':30.},
                    'per_joint_rmse':{'joint':3.415650255319866, 'gripper.pos':34.15650255319866},
                    'per_joint_abs_error_p95':{'joint':4.8, 'gripper.pos':48.},
                    'gripper_mae':30., 'opening_action_pairs':1,
                    'opening_gripper_mae':10., 'opening_gripper_signed_error':-10.}
        for module in modules:
            with self.subTest(module=module.__name__):
                metric = module.ActionMetrics(['joint','gripper.pos'], [10.,100.], 1)
                metric.update(np.array([[[1.,-10.],[999.,999.]]]), np.zeros((1,2,2)),
                              np.array([[True,False]]), np.array([[True,True]]))
                metric.update(np.array([[[3.,30.],[5.,50.]]]), np.zeros((1,2,2)),
                              np.array([[True,True]]), np.array([[False,False]]))
                self.assertEqual(metric.summary(), expected)

    def test_no_opening_is_null_and_empty_metrics_are_rejected(self):
        metric=shared('metrics').ActionMetrics(['gripper.pos'],[100.],0)
        with self.assertRaisesRegex(ValueError,'No valid'):
            metric.summary()
        metric.update(np.zeros((1,1,1)),np.zeros((1,1,1)),np.array([[True]]),np.array([[False]]))
        self.assertIsNone(metric.summary()['opening_gripper_mae'])
        self.assertIsNone(metric.summary()['opening_gripper_signed_error'])

    def test_nonfinite_actions_are_rejected_even_if_masked(self):
        metric=shared('metrics').ActionMetrics(['gripper.pos'],[100.],0)
        with self.assertRaisesRegex(ValueError,'finite'):
            metric.update(np.array([[[np.nan]]]),np.zeros((1,1,1)),np.array([[False]]),np.array([[False]]))


class SharedDatasetContractTests(unittest.TestCase):
    def test_fixed_split_and_returned_ids_do_not_mutate_contract(self):
        module=shared('dataset_contract')
        payload={'val':[26,32,47,19,43],'test':[14,46,40,25,29]}
        result=module.validation_ids(payload);result[0]=999
        self.assertEqual(module.validation_ids(payload),[26,32,47,19,43])
        with self.assertRaisesRegex(ValueError,'fixed'):
            module.validation_ids({'val':payload['test'],'test':payload['val']})

    def test_six_named_actions_and_30_fps_required(self):
        module=shared('dataset_contract')
        names=['a','b','c','d','e','gripper.pos']
        meta=SimpleNamespace(fps=30,features={'action':{'shape':[6],'names':names}})
        self.assertEqual(module.action_names(meta),names)
        for fps,shape,altered_names in [(20,[6],names),(30,[5],names),(30,[6],names[:-1]+['unknown'])]:
            with self.subTest(fps=fps,shape=shape,names=altered_names),self.assertRaises(ValueError):
                module.action_names(SimpleNamespace(fps=fps,features={'action':{'shape':shape,'names':altered_names}}))

    def normalizer(self, root, *, count=13090, normalizers=1, ranges=None):
        pipeline={'steps':[{'registry_name':'normalizer_processor','state_file':'stats.safetensors'}]*normalizers}
        (root/'policy_preprocessor.json').write_text(json.dumps(pipeline))
        ranges=torch.tensor(ranges if ranges is not None else [1.,2.,3.,4.,5.,100.])
        save_file({'action.count':torch.tensor([count]),'action.min':torch.zeros(len(ranges)),
                   'action.max':ranges},str(root/'stats.safetensors'))

    def test_saved_ranges_preserve_train_only_count_and_content_hash(self):
        module=shared('dataset_contract')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.normalizer(root)
            ranges,digest=module.saved_action_ranges(root)
            np.testing.assert_array_equal(ranges,[1.,2.,3.,4.,5.,100.])
            self.assertEqual(digest,hashlib.sha256((root/'stats.safetensors').read_bytes()).hexdigest())

    def test_normalizer_rejects_wrong_count_ambiguous_state_and_nonpositive_ranges(self):
        module=shared('dataset_contract')
        for kwargs in [{'count':16376},{'normalizers':0},{'normalizers':2},{'ranges':[1.]*5},
                       {'ranges':[1.,2.,3.,4.,5.,0.]}]:
            with self.subTest(kwargs=kwargs),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);self.normalizer(root,**kwargs)
                with self.assertRaises(ValueError):module.saved_action_ranges(root)


class SharedArtifactTests(unittest.TestCase):
    def test_streaming_hash_matches_known_bytes_and_old_training_entry(self):
        module=shared('artifacts')
        from scripts.training.train_drawer_edge50_smolvla import sha256
        from src.drawer_edge_pipeline.evaluate_diffusion import file_hash
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'artifact'
            for data in [b'',b'abc',b'a'*(1024*1024+17)]:
                path.write_bytes(data)
                for fn in [module.file_hash,file_hash,sha256]:
                    self.assertEqual(fn(path),hashlib.sha256(data).hexdigest())

    def test_csv_exclusive_write_does_not_modify_existing_file(self):
        module=shared('artifacts')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'metrics.csv';path.write_bytes(b'preserve')
            with self.assertRaises(FileExistsError):
                module.write_metrics_csv(path,[],['seed'])
            self.assertEqual(path.read_bytes(),b'preserve')

    def test_report_formats_match_pre_refactor_output_snapshots(self):
        from src.drawer_edge_pipeline import evaluate_diffusion as dp, evaluate_diffusion_heldout as held, evaluate_smolvla as smol
        fixture=json.loads((ROOT/'tests/fixtures/evaluation_v1_reports.json').read_text())
        with tempfile.TemporaryDirectory() as temp:
            for name,fn in [('dp_validation',dp.write_report),('dp_test',held.write_report),('smolvla',smol.write_tables)]:
                root=Path(temp)/name;root.mkdir();fn(root,fixture['result'])
                for file,expected in fixture['outputs'][name].items():
                    with self.subTest(writer=name,file=file):
                        self.assertEqual((root/file).read_bytes(),expected.encode('utf-8'))


class DiffusionBatchCompatibilityTests(unittest.TestCase):
    def test_partial_batches_keep_sample_weighted_loss_and_past_offset_targets(self):
        from src.drawer_edge_pipeline import evaluate_diffusion as dp

        class SmallPolicy(torch.nn.Module):
            def reset(self):
                pass

            def forward(self, batch):
                # DP's historical denoising loss includes padding, unlike action metrics.
                return batch['action'].mean(), {}

            def predict_action_chunk(self, observations):
                if set(observations) != {'observation.state'}:
                    raise ValueError('Unexpected sampler inputs or teacher-action leakage')
                return torch.zeros(len(observations['observation.state']), 3, 6)

        dataset = []
        for index, value in enumerate([1., 2., 3.]):
            action = torch.full((4, 6), value)
            pad = torch.arange(4) >= 4-index
            action[pad] = 999.
            dataset.append({'action':action, 'action_is_pad':pad, 'episode_index':26,
                            'frame_index':index, 'observation.state':torch.zeros(6)})
        config = SimpleNamespace(n_obs_steps=2, n_action_steps=3, image_features={},
                                 input_features={'observation.state':None})
        with tempfile.TemporaryDirectory() as temp:
            row, metrics, durations = dp.evaluate_episode(
                SmallPolicy(), lambda batch:batch, lambda actions:actions, dataset, config,
                seed=1, episode=26, batch_size=2, max_batches=0, threshold=1.,
                names=['a','b','c','d','e','gripper.pos'], ranges=np.full(6,10.),
                gripper=5, device='cpu', raw_dir=Path(temp))
            self.assertEqual(row['frames'],3)
            self.assertEqual(row['valid_action_pairs'],6)
            self.assertAlmostEqual(row['denoising_loss'],251.08333333333334, places=5)
            self.assertAlmostEqual(row['normalized_mae'],1./6.)
            self.assertEqual(len(durations),2)
            with np.load(row['raw_predictions'], allow_pickle=False) as raw:
                self.assertEqual(raw['frame_index'].tolist(),[0,1,2])
                self.assertEqual(raw['target'][2,:,0].tolist(),[3.,999.,999.])
                self.assertEqual(raw['valid'].tolist(),[[True,True,True],[True,True,False],[True,False,False]])
                self.assertFalse(raw['demonstration_opening'].any())
