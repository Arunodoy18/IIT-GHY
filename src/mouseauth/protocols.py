"""The three evaluation protocols on Balabit.

A  paper     Random 80/20 *window* split per user (paper Section 5.1.3 + Algorithm 1).
             Extractor trained on the 80%; the 20% is embedded and split again into
             iForest-fit / test. Windows from one session can land on both sides.
B  session   Same idea, but split by whole *sessions*: a session is used for exactly one
             of extractor training, iForest fitting, or testing.
C  official  Balabit's own test set: extractor + iForest built from training_files,
             scored on the 816 labelled test sessions (is_illegal from public_labels.csv).
             One training session per user is held out for iForest fitting so the
             iForest sees features of data the extractor never trained on.

In A and B a window from user u is genuine for u's model and an impostor for every
other user's model. In C labels come from public_labels.csv and scores are per session
(mean of its window scores), with window-level numbers reported too.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .metrics import auc, eer
from .preprocess import WindowSet
from .train import TrainConfig, embed, train_extractor


@dataclass
class Featurizer:
    """Turns windows into feature vectors: a trained extractor, or raw flattening."""
    model: object | None

    def __call__(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            return X.reshape(len(X), -1)          # "iForest only" ablation
        return embed(self.model, X)


def _fit_featurizer(variant, ws: WindowSet, users, cfg, seed, val: WindowSet | None = None, verbose=True):
    if variant == "raw":
        return Featurizer(None), None, 0
    idx = {u: i for i, u in enumerate(users)}
    y = np.array([idx[u] for u in ws.user])
    kw = {}
    if val is not None and len(val):
        kw = dict(X_val=val.X, y_val=np.array([idx[u] for u in val.user]))
    model, hist = train_extractor(ws.X, y, len(users), variant, cfg, seed, verbose=verbose, **kw)
    from .models import count_params
    return Featurizer(model), hist, count_params(model, exclude_head=True)


def _iforest(feats: np.ndarray, seed: int) -> IsolationForest:
    return IsolationForest(n_estimators=100, random_state=seed).fit(feats)


AUTHENTICATORS = ["iforest", "iforest_pca", "ocsvm", "centroid"]


class _Authenticators:
    """Per-user one-class scorers; every score is "higher = more genuine".

    iforest      Isolation Forest on the embeddings (the paper's choice)
    iforest_pca  PCA-whitened embeddings (95% variance) -> Isolation Forest. Note that plain
                 per-feature standardisation would change nothing: iForest splits are drawn
                 uniformly between each feature's min and max, so they are scale-invariant.
    ocsvm        standardised embeddings -> one-class SVM (RBF, nu=0.1)
    centroid     standardised embeddings -> minus Euclidean distance to the user's mean
    Shared transforms (PCA, scaler) are fitted on all users' enrollment features only.
    """

    def __init__(self, names, fit_feats: dict, seed: int):
        self.names, self.seed = list(names), seed
        all_fit = np.concatenate(list(fit_feats.values()))
        self.scaler = StandardScaler().fit(all_fit)
        self.pca = PCA(n_components=0.95, whiten=True, random_state=seed).fit(all_fit) if "iforest_pca" in names else None

    def fit_user(self, name: str, F: np.ndarray):
        if name == "iforest":
            return _iforest(F, self.seed).score_samples
        if name == "iforest_pca":
            f = _iforest(self.pca.transform(F), self.seed)
            return lambda X: f.score_samples(self.pca.transform(X))
        if name == "ocsvm":
            m = OneClassSVM(kernel="rbf", gamma="scale", nu=0.1).fit(self.scaler.transform(F))
            return lambda X: m.decision_function(self.scaler.transform(X))
        if name == "centroid":
            mu = self.scaler.transform(F).mean(0)
            return lambda X: -np.linalg.norm(self.scaler.transform(X) - mu, axis=1)
        raise ValueError(name)


def _per_user_pool(fit_feats: dict, test_feats: np.ndarray, test_owner: np.ndarray, seed: int,
                   auths=("iforest",)) -> dict:
    """Modes A/B: each user's model scores the whole test pool. Returns {authenticator: per_user}."""
    A = _Authenticators(auths, fit_feats, seed)
    out = {name: {} for name in auths}
    for u, F in fit_feats.items():
        y = (test_owner == u).astype(int)
        if not 0 < y.sum() < len(y):
            continue
        for name in auths:
            score = A.fit_user(name, F)(test_feats)
            e, _ = eer(y, score)
            out[name][u] = {"auc": auc(y, score), "eer": e, "n_genuine": int(y.sum()), "n_impostor": int(len(y) - y.sum())}
    return out


def _pool_result(by_auth: dict) -> dict:
    """Primary numbers from the first authenticator, plus a summary per authenticator."""
    first = next(iter(by_auth))
    res = _summary(by_auth[first])
    if len(by_auth) > 1:
        res["by_auth"] = {k: {kk: vv for kk, vv in _summary(v).items() if kk != "per_user"} for k, v in by_auth.items()}
    return res


def _summary(per_user: dict) -> dict:
    a = [v["auc"] for v in per_user.values()]
    e = [v["eer"] for v in per_user.values()]
    return {"auc": float(np.mean(a)), "eer": float(np.mean(e)), "n_users": len(per_user), "per_user": per_user}


def split_paper(ws: WindowSet, seed: int):
    """Paper-mode split. Returns (ext_mask over ws, held WindowSet, fit_mask over held).

    ext: 80% of each user's windows (extractor training); held: the other 20%, split again
    50/50 into authenticator-fit / test (Algorithm 1, line 7).
    """
    rng = np.random.default_rng(seed)
    users = sorted(set(ws.user))
    ext_mask = np.zeros(len(ws), bool)
    for u in users:
        idx = rng.permutation(np.nonzero(ws.user == u)[0])
        ext_mask[idx[: int(0.8 * len(idx))]] = True
    held = ws.subset(~ext_mask)
    fit_mask = np.zeros(len(held), bool)
    for u in users:
        idx = rng.permutation(np.nonzero(held.user == u)[0])
        fit_mask[idx[: len(idx) // 2]] = True
    return ext_mask, held, fit_mask


def run_paper(ws: WindowSet, variant: str, cfg: TrainConfig, seed: int, verbose=True, auths=("iforest",)) -> dict:
    users = sorted(set(ws.user))
    ext_mask, held, fit_mask = split_paper(ws, seed)
    feat, hist, n_params = _fit_featurizer(variant, ws.subset(ext_mask), users, cfg, seed, verbose=verbose)

    F = feat(held.X)
    fit_feats = {u: F[fit_mask & (held.user == u)] for u in users}
    res = _pool_result(_per_user_pool(fit_feats, F[~fit_mask], held.user[~fit_mask], seed, auths))
    return {**res, "params": n_params, "history": hist}


def _split_sessions(ws: WindowSet, rng, auth_fraction=0.4):
    """Per user: sessions -> (extractor, iforest-fit, test), each session in exactly one."""
    ext, fit, test = set(), set(), set()
    for u in sorted(set(ws.user)):
        sess = rng.permutation(sorted(set(ws.session[ws.user == u])))
        n_auth = max(2, round(auth_fraction * len(sess)))
        auth, ext_s = sess[:n_auth], sess[n_auth:]
        half = max(1, len(auth) // 2)
        ext.update(ext_s)
        fit.update(auth[:half])
        test.update(auth[half:])
    return ext, fit, test


# Overfitting controls tried by `--tune`. The first entry is the paper's setting (AdamW defaults, no dropout).
TUNE_GRID = [dict(dropout=d, weight_decay=w) for d in (0.0, 0.3) for w in (0.01, 0.1)]


def _hold_out_sessions(ws: WindowSet, sessions: set, rng, fraction=0.2) -> set:
    """Pick about `fraction` of each user's extractor sessions (at least one) for validation."""
    val = set()
    for u in sorted(set(ws.user)):
        mine = rng.permutation(sorted(set(ws.session[ws.user == u]) & sessions))
        if len(mine) > 1:
            val.update(mine[: max(1, round(fraction * len(mine)))])
    return val


def run_session(ws: WindowSet, variant: str, cfg: TrainConfig, seed: int, verbose=True, auths=("iforest",),
                session_val: bool = False, tune: bool = False) -> dict:
    """session_val: early-stop on whole held-out sessions instead of random windows.
    tune: train every TUNE_GRID setting and keep the one with the lowest validation loss. Only that
    one is scored, so the test sessions never influence the choice. Implies session_val.
    """
    rng = np.random.default_rng(seed)
    users = sorted(set(ws.user))
    ext, fit, test = _split_sessions(ws, rng)
    in_ = lambda s: np.isin(ws.session, list(s))
    val_ws = None
    if session_val or tune:
        val_s = _hold_out_sessions(ws, ext, rng)
        ext, val_ws = ext - val_s, ws.subset(in_(val_s))
    best, tuning = None, []
    for kw in (TUNE_GRID if tune and variant != "raw" else [{}]):
        fitted = _fit_featurizer(variant, ws.subset(in_(ext)), users, replace(cfg, **kw), seed, val=val_ws, verbose=verbose)
        if fitted[1] is None:                        # "raw" trains nothing
            best = (0.0, fitted)
            break
        loss = min(fitted[1].val_loss)
        tuning.append({**kw, "val_loss": loss})
        if best is None or loss < best[0]:
            best = (loss, fitted)
    feat, hist, n_params = best[1]

    fit_ws, test_ws = ws.subset(in_(fit)), ws.subset(in_(test))
    F_fit, F_test = feat(fit_ws.X), feat(test_ws.X)
    fit_feats = {u: F_fit[fit_ws.user == u] for u in users}
    res = _pool_result(_per_user_pool(fit_feats, F_test, test_ws.user, seed, auths))
    if tune:
        res["tuning"] = tuning
    return {**res, "params": n_params, "history": hist}


def run_user_split(ws: WindowSet, variant: str, cfg: TrainConfig, seed: int, within: str = "random",
                   ext_fraction: float = 0.6, verbose=True, auths=("iforest",)) -> dict:
    """SapiMouse protocol (paper Section 5.1.3): a random 60% of *users* train the extractor;
    the other 40% are unseen users used only for authentication.

    within="random"  (paper)   each auth user's windows split 50/50 at random into iForest-fit / test
    within="session" (session) iForest fitted on the 3-min (and any longer) sessions, tested on the
                               1-min session, i.e. genuine trials come from a different session
    """
    rng = np.random.default_rng(seed)
    users = rng.permutation(sorted(set(ws.user)))
    n_ext = int(round(ext_fraction * len(users)))
    ext_users, auth_users = sorted(users[:n_ext]), sorted(users[n_ext:])
    feat, hist, n_params = _fit_featurizer(variant, ws.subset(np.isin(ws.user, ext_users)), ext_users, cfg, seed, verbose=verbose)

    auth = ws.subset(np.isin(ws.user, auth_users))
    F = feat(auth.X)
    if within == "random":
        fit_mask = np.zeros(len(auth), bool)
        for u in auth_users:
            idx = rng.permutation(np.nonzero(auth.user == u)[0])
            fit_mask[idx[: len(idx) // 2]] = True
    elif within == "session":
        fit_mask = ~np.char.endswith(auth.session.astype(str), "1min")
    else:
        raise ValueError(within)
    fit_feats = {u: F[fit_mask & (auth.user == u)] for u in auth_users}
    fit_feats = {u: f for u, f in fit_feats.items() if len(f)}
    res = _pool_result(_per_user_pool(fit_feats, F[~fit_mask], auth.user[~fit_mask], seed, auths))
    return {**res, "params": n_params, "history": hist}


def run_official(train_ws: WindowSet, test_ws: WindowSet, variant: str, cfg: TrainConfig, seed: int, verbose=True,
                 auths=("iforest",)) -> dict:
    rng = np.random.default_rng(seed)
    users = sorted(set(train_ws.user))
    held = set()
    for u in users:                         # one training session per user for authenticator fitting
        sess = sorted(set(train_ws.session[train_ws.user == u]))
        held.add(sess[rng.integers(len(sess))])
    held_mask = np.isin(train_ws.session, list(held))
    feat, hist, n_params = _fit_featurizer(
        variant, train_ws.subset(~held_mask), users, cfg, seed, val=train_ws.subset(held_mask), verbose=verbose
    )

    fit_ws = train_ws.subset(held_mask)
    F_fit, F_test = feat(fit_ws.X), feat(test_ws.X)
    fit_feats = {u: F_fit[fit_ws.user == u] for u in users}
    A = _Authenticators(auths, fit_feats, seed)
    sess_res = {a: {} for a in auths}
    win_res = {a: {} for a in auths}
    for u in users:
        m = test_ws.user == u
        if not m.any():
            continue
        y_win = (test_ws.is_illegal[m] == 0).astype(int)
        sess = test_ws.session[m]
        uniq = np.unique(sess)
        s_y = np.array([y_win[sess == s][0] for s in uniq])
        for a in auths:
            score = A.fit_user(a, fit_feats[u])(F_test[m])
            s_score = np.array([score[sess == s].mean() for s in uniq])   # session score = mean window score
            if 0 < s_y.sum() < len(s_y):
                e, _ = eer(s_y, s_score)
                sess_res[a][u] = {"auc": auc(s_y, s_score), "eer": e, "n_genuine": int(s_y.sum()), "n_impostor": int(len(s_y) - s_y.sum())}
            if 0 < y_win.sum() < len(y_win):
                e, _ = eer(y_win, score)
                win_res[a][u] = {"auc": auc(y_win, score), "eer": e}
    res = _pool_result(sess_res)
    win = _summary(win_res[auths[0]])
    if "by_auth" in res:
        for a in auths:
            w = _summary(win_res[a])
            res["by_auth"][a].update(window_auc=w["auc"], window_eer=w["eer"])
    return {**res, "window_auc": win["auc"], "window_eer": win["eer"], "params": n_params, "history": hist}
