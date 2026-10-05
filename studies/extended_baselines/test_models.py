import unittest
import numpy as np
import torch
from models import moments, pooled, multilevel_path, RidgeModel, Scaler, person_weights
from apfl import forward, mixture, losses, train_path, APFLModel
from run import score_day, score_pair, pair_scores, P


class RidgeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.x = rng.normal(size=(21,3))
        self.people = np.array(['a']*5+['b']*7+['c']*9)
        self.y = self.x[:,0]*2 + np.where(self.people=='a',1.,-1.) + rng.normal(size=21)*.1
        self.names,self.mats,self.vecs = moments(self.x,self.y,self.people)

    def test_multilevel_matches_dense_augmented_normal_equations(self):
        lg,ll = .12,.34
        model = next(multilevel_path(self.names,self.mats,self.vecs,ll,(lg,)))[1]
        z = np.column_stack([np.ones(len(self.x)),self.x])
        design = np.concatenate([z]+[z*(self.people==p)[:,None] for p in self.names],axis=1)
        w = person_weights(self.people)
        penalty = np.array([0.]+[lg]*3+[ll/3]*12)
        coef = np.linalg.solve(design.T@(w[:,None]*design)+np.diag(penalty),design.T@(w*self.y))
        np.testing.assert_allclose(model.predict(self.x,self.people),design@coef,atol=1e-10)

    def test_large_personal_penalty_approaches_pooled(self):
        model = next(multilevel_path(self.names,self.mats,self.vecs,1e8,(.1,)))[1]
        other = pooled(self.mats,self.vecs,.1)
        np.testing.assert_allclose(model.predict(self.x,self.people),other.predict(self.x,self.people),atol=1e-7)

    def test_duplicate_person_rows_do_not_reweight_people(self):
        duplicate = np.flatnonzero(self.people=='a')
        _,m,v = moments(np.concatenate([self.x,self.x[duplicate]]),np.r_[self.y,self.y[duplicate]],np.r_[self.people,self.people[duplicate]])
        np.testing.assert_allclose(m,self.mats,atol=1e-14)
        np.testing.assert_allclose(v,self.vecs,atol=1e-14)

    def test_scaler_is_frozen_and_roundtrip_coefficients(self):
        scaler = Scaler().fit(self.x,self.people)
        original = scaler.snapshot()
        scaler.transform(self.x*100)
        self.assertEqual(original,scaler.snapshot())
        model = next(multilevel_path(self.names,self.mats,self.vecs,.1,(1.,)))[1]
        np.testing.assert_array_equal(model.predict(self.x,self.people),RidgeModel.restore(model.snapshot()).predict(self.x,self.people))

    def test_pair_antisymmetry(self):
        model = pooled(self.mats,self.vecs,.1)
        first = pair_scores(model,self.x,self.x[::-1],self.people)
        second = pair_scores(model,self.x[::-1],self.x,self.people)
        np.testing.assert_array_equal(first,-second)


class APFLTests(unittest.TestCase):
    def test_mixture_endpoints(self):
        private = {'w1':torch.ones(2,3,4),'b1':torch.ones(2,4),'w2':torch.ones(2,4,1),'b2':torch.ones(2,1)}
        shared = {k:v*2 for k,v in private.items()}
        for alpha,expected in [(torch.zeros(2),shared),(torch.ones(2),private)]:
            for key,value in mixture(private,shared,alpha).items():
                torch.testing.assert_close(value,expected[key])

    def test_alpha_gradient_matches_finite_difference_and_clients_do_not_mix(self):
        torch.manual_seed(2)
        shapes = {'w1':(2,3,4),'b1':(2,4),'w2':(2,4,1),'b2':(2,1)}
        private = {k:torch.randn(s,dtype=torch.float64) for k,s in shapes.items()}
        shared = {k:v*.3 for k,v in private.items()}
        a = torch.tensor([.4,.6],dtype=torch.float64,requires_grad=True)
        x,y = torch.randn(2,5,3,dtype=torch.float64),torch.randn(2,5,dtype=torch.float64)
        fn = lambda b: losses(forward(mixture(private,shared,b),x),y,'regression')
        grad = torch.autograd.grad(fn(a),a)[0]
        for i in range(2):
            delta = torch.zeros(2,dtype=torch.float64);delta[i]=1e-6
            numerical = (fn(a+delta)-fn(a-delta))/2e-6
            self.assertAlmostEqual(float(grad[i]),float(numerical.detach()),places=6)
        modified = x.clone(); modified[0] *= 10
        torch.testing.assert_close(forward(private,x)[1],forward(private,modified)[1])

    def test_small_problem_training_and_serialization(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(40,2))
        y = x[:,0]*2-x[:,1]
        people = ['a']*20+['b']*20
        checkpoints = list(train_path(x,y,people,'regression',.05,.001,checkpoints=(1,80)))
        initial,final = [m.predict(x,people) for _,m in checkpoints]
        self.assertLess(np.mean((final-y)**2),np.mean((initial-y)**2))
        model = checkpoints[-1][1]
        self.assertTrue(np.all((model.alpha>=0)&(model.alpha<=1)))
        np.testing.assert_array_equal(final,APFLModel.restore(model.snapshot()).predict(x,people))


class ScoringTests(unittest.TestCase):
    def test_macro_accuracy_does_not_pool_people(self):
        rows = [{'id':str(i),'participant':p,'label':y} for i,(p,y) in enumerate(zip(['a']*3+['b']*2,[1,2,3,1,2]))]
        result = score_day(rows,np.array([1,2,3,2,1]))['summary']
        self.assertEqual(result['macro_in_claim_accuracy'],.5)
        self.assertEqual(result['pooled_in_claim_accuracy'],.75)

    def test_day_and_pair_scoring_match_with_ties_and_abstention(self):
        rows = [{'participant':'p','label':y} for y in (1,2,2,3)]
        pred = np.array([3,2,2,1.])
        a = score_day(rows,pred)
        ix = P.pair_indices(rows)
        b = score_pair(rows,ix,pred[ix[0]]-pred[ix[1]],0.)
        for k in ('wins','ties','losses','declared_pairs'):
            self.assertEqual(a['per_participant']['p'][k],b['per_participant']['p'][k])


if __name__ == '__main__':
    unittest.main()
