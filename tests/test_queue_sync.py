"""Check queue-drain dispatch and continuation of unresolved log trajectories."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock
import numpy as np
from model.shared_eqn import Parameters
from scripts.phase_space import init_worker, classify_seed
from scripts import phase_space
from app.core import worker


class QueueSyncTests(unittest.TestCase):
    def test_queue_pending_does_not_launch(self):
        repo=MagicMock()
        repo.connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value=(1,)
        with patch.object(worker.subprocess,'Popen') as launch:
            worker.sync_if_queue_empty(repo)
            launch.assert_not_called()

    def test_missing_batch_does_not_launch(self):
        repo=MagicMock()
        repo.connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value=None
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch.object(worker,'ROOT',root),patch.object(worker,'STATE',root/'state'),patch.object(worker.subprocess,'Popen') as launch:
                worker.sync_if_queue_empty(repo)
                launch.assert_not_called()
                self.assertIn('not found',(root/'state'/'git_sync.log').read_text())

    def test_no_repeated_sync_in_idle_loop(self):
        # The hook occurs only after a job, not on each idle iteration.
        import inspect
        source=inspect.getsource(worker.work_loop)
        self.assertIn('run_job(repo, job)\n                sync_if_queue_empty(repo)',source)


class HorizonTests(unittest.TestCase):
    def test_extension_resumes_log_state(self):
        p=Parameters(N_wc=100.8,H=4.)
        # No target: the classifier must reach the hard cap and remain unresolved.
        init_worker(p,[],500.,extension_days=1500.)
        seen=[]
        def segment(p,z,span,**kwargs):
            z=np.array(z);seen.append((z.copy(),span[1]-span[0]))
            end=z-.001
            sol=MagicMock();sol.y=np.column_stack((z,end));sol.sol=lambda t:np.repeat(end[:,None],len(t),axis=1)
            return sol,[{'accepted':True}]
        with patch('scripts.log_integration.integrate_segment',side_effect=segment):
            row=classify_seed(([1.,1.,1.],0,0),keep_path=False)
        self.assertEqual(row['label'],-1)
        self.assertEqual(row['days'],1500.)
        self.assertEqual(row['extensions'],2)
        self.assertEqual(sum(dt for _,dt in seen),1500.)
        for (z,_),(next_z,_) in zip(seen,seen[1:]):np.testing.assert_allclose(next_z,z-.001)

    def test_resolved_seed_never_extended(self):
        p=Parameters(N_wc=100.8,H=4.)
        from model.shared_eqn import solve_equilibria
        eq=solve_equilibria(p)
        targets=phase_space.make_targets(p,eq,None,None)
        point=next(e for e in eq if e.community=='MSP')
        init_worker(p,targets,500.,extension_days=1500.)
        row=classify_seed((point.biomass,0,0),keep_path=False)
        self.assertGreaterEqual(row['label'],0)
        self.assertEqual(row['extensions'],0)
        self.assertEqual(row['days'],500.)

    def test_numerical_failure_does_not_extend(self):
        p=Parameters(N_wc=100.8,H=4.)
        init_worker(p,[],500.,extension_days=1500.)
        with patch('scripts.log_integration.integrate_segment',return_value=(None,[{'accepted':False}])) as solve:
            row=classify_seed(([1.,1.,1.],0,0),keep_path=False)
        self.assertEqual(row['extensions'],0)
        self.assertEqual(row['label'],-1)
        self.assertEqual(solve.call_count,1)
