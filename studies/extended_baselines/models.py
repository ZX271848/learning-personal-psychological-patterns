"""Exact equal-person pooled/multilevel ridge, including least-squares pairs."""
import numpy as np


LAMBDAS = (1e-4, 1e-3, 1e-2, .1, 1., 10., 100.)


def person_weights(persons):
    persons = np.asarray(persons)
    names, counts = np.unique(persons, return_counts=True)
    lookup = dict(zip(names, counts))
    return np.array([1 / lookup[p] / len(names) for p in persons])


class Scaler:
    def fit(self, x, persons):
        w = person_weights(persons)
        self.mean = np.average(x, axis=0, weights=w)
        sd = np.sqrt(np.average((x-self.mean)**2, axis=0, weights=w))
        self.scale = np.where(sd > 1e-12, sd, 1.)
        return self

    def transform(self, x):
        return (np.asarray(x, dtype=float)-self.mean)/self.scale

    def snapshot(self):
        return {'mean': self.mean.tolist(), 'scale': self.scale.tolist()}


def moments(x, y, persons):
    x = np.column_stack([np.ones(len(x)), x])
    persons = np.asarray(persons)
    names = sorted(set(persons))
    mats, vecs = [], []
    for name in names:
        a, b = x[persons == name], y[persons == name]
        mats.append(a.T @ a / len(a))
        vecs.append(a.T @ b / len(a))
    return names, np.asarray(mats), np.asarray(vecs)


class RidgeModel:
    def __init__(self, coef, deviations=None):
        self.coef = np.asarray(coef)
        self.deviations = deviations or {}

    def predict(self, x, persons):
        a = np.column_stack([np.ones(len(x)), x])
        result = a @ self.coef
        persons = np.asarray(persons)
        for name, coef in self.deviations.items():
            ix = persons == name
            result[ix] += a[ix] @ coef
        return result

    def snapshot(self):
        return {'type': 'ridge', 'coef': self.coef.tolist(),
                'deviations': {p: c.tolist() for p,c in self.deviations.items()}}

    @classmethod
    def restore(cls, data):
        return cls(data['coef'], {p: np.asarray(c) for p,c in data['deviations'].items()})


def pooled(mats, vecs, penalty):
    regularizer = np.eye(mats.shape[-1]) * penalty
    regularizer[0, 0] = 0
    return RidgeModel(np.linalg.solve(mats.mean(axis=0)+regularizer, vecs.mean(axis=0)))


def multilevel_path(names, mats, vecs, local_penalty, global_penalties=LAMBDAS):
    """Schur elimination of personal deviations; reuse solves across lambda_global."""
    p = mats.shape[-1]
    a = mats + local_penalty * np.eye(p)
    # A^-1 M and A^-1 r in one solve. Ridge guarantees invertibility.
    solved = np.linalg.solve(a, np.concatenate([mats, vecs[:, :, None]], axis=2))
    am, ar = solved[:, :, :p], solved[:, :, p]
    schur = (mats - mats @ am).mean(axis=0)
    rhs = (vecs - (mats @ ar[:, :, None])[:, :, 0]).mean(axis=0)
    schur = (schur + schur.T)/2
    for penalty in global_penalties:
        reg = np.eye(p)*penalty
        reg[0, 0] = 0
        coef = np.linalg.solve(schur+reg, rhs)
        deviations = ar - (am @ coef[:, None])[:, :, 0]
        yield penalty, RidgeModel(coef, dict(zip(names, deviations)))
