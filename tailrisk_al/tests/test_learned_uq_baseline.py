"""Faithfulness, isolation and restart checks; no neural optimizer updates."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from tailrisk_al import predictive_uq_model as m
from tailrisk_al import learned_uq_acquisition as a
from tailrisk_al import run_learned_uq_baseline as r
from tailrisk_al.model import DeepONet1D, seed_everything


def fixture():
    random = np.random.default_rng(123)
    data = dict(train_a=random.normal(size=(1100,8)).astype(np.float32),
        train_u=random.normal(size=(1100,8)).astype(np.float32),
        train_regime=np.arange(1100)%5,
        val_a=random.normal(size=(10,8)).astype(np.float32),
        val_u=random.normal(size=(10,8)).astype(np.float32),
        x=random.normal(size=(8,2)).astype(np.float32))
    mean = dict(epochs=2,batch_size=64,learning_rate=.001,weight_decay=1e-6,width=8,depth=1,latent_dim=4,
                eval_every=2,log_every=2)
    uq = m.UQConfig(epochs=2,batch_size=64,eval_every=1,head_width=8)
    mu = data["train_a"].mean(axis=0,keepdims=True).astype(np.float32)
    std = np.maximum(data["train_a"].std(axis=0,keepdims=True),1e-6).astype(np.float32)
    job = dict(job_id="fixture_seed42",pde="ce",seed=42,dataset="synthetic",initial_indices=list(range(256)),
        initial_model_seed=12059,final_config=mean,branch_dim=8,trunk_dim=2,output_dim=8,
        input_mean_sha256=r.array_digest(mu),input_std_sha256=r.array_digest(std))
    plan = dict(jobs=[job],device="cpu",runtime=r.runtime(),source_sha256={},uq_config=uq.to_dict(),
        semantics=dict(interpretation="synthetic"),references=[dict(pde="ce",seed=42,method=method,budget=b,
        validation={k:.1 for k in r.METRICS},test={k:.1 for k in r.METRICS}) for b in r.BUDGETS for method in r.BASELINES])
    return data,job,plan,uq,mu,std


class LearnedUQTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_mean_initialization_and_context_all_enter_network(self):
        for branch_dim,trunk_dim,out_dim in ((131,1,128),(128,1,128),(1024,2,1024),(387,4,384)):
            cfg = dict(width=128,depth=3,latent_dim=64)
            model = m.create_model(branch_dim,trunk_dim,cfg,100,m.UQConfig())
            seed_everything(100)
            original = DeepONet1D(branch_dim,128,3,64,trunk_dim)
            inputs = torch.randn(2,branch_dim,requires_grad=True)
            x = torch.randn(out_dim,trunk_dim)
            mu,s = model(inputs,x)
            torch.testing.assert_close(mu,original(inputs,x),rtol=0,atol=0)
            torch.testing.assert_close(s,torch.zeros(2),rtol=0,atol=0)
            mu.sum().backward()
            if branch_dim in (131,387):
                self.assertGreater(float(inputs.grad[:,-3:].abs().sum()),0.)
            self.assertEqual(tuple(model.uncertainty[-1].weight.shape),(1,128))

    def test_gaussian_nll_matches_distribution_and_joint_gradients(self):
        mu = torch.tensor([[1.,2.],[3.,-1.]],requires_grad=True)
        s = torch.tensor([.2,-.3],requires_grad=True)
        target = torch.tensor([[.2,1.],[-.5,.1]])
        actual = m.gaussian_nll(mu,s,target)
        expected = -torch.distributions.Normal(mu.double(),s.double().exp()[:,None]).log_prob(target.double()).mean()
        torch.testing.assert_close(actual,expected,rtol=1e-13,atol=1e-13)
        actual.backward()
        self.assertGreater(float(mu.grad.abs().sum()),0.)
        self.assertGreater(float(s.grad.abs().sum()),0.)
        self.assertLess(float(m.gaussian_nll(torch.zeros((2,2)),torch.full((2,),-2.),torch.zeros((2,2)))),0.)

    def test_nll_never_silently_clips_or_masks_bad_values(self):
        for value in (float("nan"),float("inf"),301.,-301.):
            with self.assertRaises(FloatingPointError):
                m.gaussian_nll(torch.zeros((1,2)),torch.tensor([value]),torch.zeros((1,2)))
        with self.assertRaises(ValueError):
            m.gaussian_nll(torch.zeros((1,2)),torch.zeros((1,2)),torch.zeros((1,2)))

    def test_joint_loss_reaches_both_model_paths_and_uq_observes_context(self):
        model = m.create_model(387,4,dict(width=128,depth=3,latent_dim=64),101,m.UQConfig())
        inputs = torch.randn(3,387,requires_grad=True)
        x = torch.randn(12,4)
        mu,s = model(inputs,x)
        m.gaussian_nll(mu,s,torch.randn_like(mu)*.1).backward()
        for parameter in (model.mean_model.branch.net[0].weight,model.mean_model.trunk.net[0].weight,
                          model.uncertainty[-1].weight):
            self.assertIsNotNone(parameter.grad)
            self.assertGreater(float(parameter.grad.abs().sum()),0.)
        # At initialization sigma=1. After a synthetic output-weight change,
        # the already-connected UQ path sees the three observable contexts.
        with torch.no_grad(): model.uncertainty[-1].weight.fill_(.01)
        inputs.grad = None
        model(inputs,x)[1].sum().backward()
        self.assertGreater(float(inputs.grad[:,-3:].abs().sum()),0.)

    def test_ranking_global_topk_ties_and_finite_guards(self):
        np.testing.assert_array_equal(a.top_uncertainty([8,3,5,1],[2.,3.,3.,1.],2),[3,5])
        np.testing.assert_array_equal(a.top_uncertainty([9,7,4],[0.,0.,0.],2),[4,7])
        self.assertEqual(len(a.top_uncertainty([1],[0.],0)),0)
        with self.assertRaises(FloatingPointError): a.top_uncertainty([1],[np.nan],1)
        with self.assertRaises(ValueError): a.top_uncertainty([1,1],[1.,2.],1)
        with self.assertRaises(ValueError): a.top_uncertainty([1],[0.],2)

    def test_query_never_reads_candidate_or_validation_labels(self):
        data,job,plan,_,_,_ = fixture()
        class Forbidden:
            def __getitem__(self,key): raise AssertionError("Candidate/validation label read during query")
        queried = np.asarray(job["initial_indices"])
        guarded = dict(data,train_u=Forbidden(),val_u=Forbidden())
        model = r.make_uq(job,plan)
        fake = dict(payload=dict(training=dict(end_state_sha256=r.state_digest(model))))
        with tempfile.TemporaryDirectory() as name, mock.patch.object(r,"load_uq",return_value=model):
            payload = r.execute_query(job,plan,guarded,queried,Path(name),fake,1,torch.device("cpu"),Path(name))
            self.assertFalse(payload["candidate_labels_used"])
            self.assertFalse(payload["used_test_arrays"])
            self.assertEqual(len(payload["added_indices"]),256)
            self.assertFalse(set(payload["added_indices"])&set(queried))

    def test_warm_network_fresh_optimizer_exact_schedule_without_updates(self):
        data,job,plan,uq,mu,std = fixture()
        model = r.make_uq(job,plan)
        with torch.no_grad():
            model.mean_model.bias.fill_(.0123)
        inherited = r.state_digest(model)
        created = []
        factory = a.make_optimizer
        def observe(model,config):
            optimizer = factory(model,config)
            self.assertFalse(optimizer.state)
            created.append(optimizer)
            return optimizer
        with tempfile.TemporaryDirectory() as name, \
                mock.patch.object(torch.optim.Adam,"step",autospec=True) as step, \
                mock.patch.object(a,"make_optimizer",side_effect=observe), mock.patch("builtins.print"):
            for i in (1,2):
                folder = Path(name)/str(i); folder.mkdir()
                trained = a.train_uq_round(model,data["train_a"][:8],data["train_u"][:8],data["x"],mu,std,
                    uq,101+i,torch.device("cpu"),folder)
                self.assertEqual(trained["start_state_sha256"],inherited)
                self.assertEqual(trained["end_state_sha256"],inherited)
                self.assertEqual([row["learning_rate"] for row in trained["history"]],[.00025,.0002475])
            self.assertEqual(step.call_count,4)
            self.assertIsNot(created[0],created[1])
        self.assertEqual(a.learning_rate(1500,m.UQConfig()),5e-5)

    def test_initial_then_full_pipeline_reuses_uq_and_retains_everything(self):
        data,job,plan,_,_,_ = fixture()
        with tempfile.TemporaryDirectory() as name, \
                mock.patch.object(r,"ROOT",Path(name)), \
                mock.patch.object(r,"OUTPUT",Path(name)/"out"), \
                mock.patch.object(r,"read_arrays",return_value=data), \
                mock.patch.object(r,"read_test",return_value=(data["val_a"],data["val_u"])) as test, \
                mock.patch.object(torch.optim.Adam,"step",autospec=True) as uq_step, \
                mock.patch.object(torch.optim.AdamW,"step",autospec=True) as final_step, \
                mock.patch("builtins.print"):
            r.run(plan,"initial_uq")
            self.assertEqual(test.call_count,0)
            root = r.OUTPUT
            before = {p.relative_to(root):r.sha256(p) for p in (root/job["job_id"]/"uq_n256").rglob("*") if p.is_file()}
            self.assertEqual(uq_step.call_count,8)
            r.run(plan,"baseline",True)
            self.assertEqual(uq_step.call_count,48)  # 3 fits, no repeated initial fit
            self.assertEqual(final_step.call_count,48)
            self.assertEqual(test.call_count,2)
            self.assertEqual(before,{p.relative_to(root):r.sha256(p) for p in (root/job["job_id"]/"uq_n256").rglob("*") if p.is_file()})
            b512 = r.read_json(root/job["job_id"]/"final_b512/result.json")
            b1024 = r.read_json(root/job["job_id"]/"final_b1024/result.json")
            self.assertTrue(set(b512["payload"]["selected_indices"]).issubset(b1024["payload"]["selected_indices"]))
            self.assertEqual(b1024["payload"]["final_seed"],42+13*1024)
            final_path = root/job["job_id"]/"final_b1024"/b1024["attempt"]/"model.pt"
            ck = torch.load(final_path,map_location="cpu",weights_only=False)
            self.assertFalse(any("uncertainty" in k or "mean_model" in k for k in ck["model"]))
            self.assertEqual(ck["config"],job["final_config"])
            snapshots = {p.relative_to(root):r.sha256(p) for p in root.rglob("*") if p.is_file()}
            r.run(plan,"baseline",True)
            self.assertEqual(uq_step.call_count,48)
            self.assertEqual(final_step.call_count,48)
            self.assertEqual(snapshots,{p.relative_to(root):r.sha256(p) for p in root.rglob("*") if p.is_file()})
            # Synthetic UQ is worse than frozen .1 baselines: negative gains stay.
            with (root/"paired_comparisons.csv").open() as f:
                import csv
                rows = list(csv.DictReader(f))
            self.assertTrue(any(float(row["gain_percent"])<0 for row in rows if row["comparison"].startswith("learned_uq_vs")))
            partial = root/job["job_id"]/"query_01"/"result.json"
            result = r.read_json(partial)
            trace = partial.parent/result["attempt"]/"acquisition.npz"
            trace.write_bytes(b"tampered")
            with self.assertRaises(ValueError): r.validate_unit(partial.parent,result,result["key"])

    def test_recorded_failure_not_retried_and_interruption_preserved(self):
        with tempfile.TemporaryDirectory() as name, mock.patch("builtins.print"):
            folder = Path(name)/"unit"
            with self.assertRaises(KeyboardInterrupt):
                r.unit(folder,dict(id=1),lambda path:(_ for _ in ()).throw(KeyboardInterrupt()))
            self.assertTrue((folder/"attempt_0001/interrupted.json").exists())
            fail = mock.Mock(side_effect=FloatingPointError("synthetic nonfinite"))
            result = r.unit(folder,dict(id=1),fail)
            self.assertEqual(result["status"],"failed")
            self.assertEqual(result["attempt"],"attempt_0002")
            hashes = {p.relative_to(folder):r.sha256(p) for p in folder.rglob("*") if p.is_file()}
            self.assertEqual(r.unit(folder,dict(id=1),fail),result)
            self.assertEqual(fail.call_count,1)
            self.assertEqual(hashes,{p.relative_to(folder):r.sha256(p) for p in folder.rglob("*") if p.is_file()})
            with self.assertRaises(ValueError): r.unit(folder,dict(id=2),fail)

    def test_real_plan_all_methods_tasks_budgets_and_seeds(self):
        plan = r.build_plan("cuda")
        self.assertEqual(len(plan["jobs"]),12)
        self.assertEqual(len(plan["references"]),144)
        self.assertEqual(plan["cost"]["total_gradient_updates"],979200)
        self.assertEqual(plan["cost"]["initial_uq_gradient_updates"],144000)
        self.assertEqual(plan["cost"]["training_presentations"],35020800)
        self.assertEqual(plan["uq_config"]["epochs"],1500)
        for job in plan["jobs"]:
            np.testing.assert_array_equal(job["initial_indices"],r.initial_ids(job["seed"]))
            self.assertEqual(job["final_config"]["eval_every"],40 if job["pde"]=="burgers" else 20)
        r.check_sources(plan)


if __name__=="__main__":
    unittest.main()
