"""RegPix3D pipeline helpers from evaluate f3d semantic visibility."""

import numpy as np

import torch

from torch.nn import functional as F

from evaluate_v2_fused_targets import gpu, score_whiten, standardize

from evaluate_v2_joint_adapter import joint_basis

from sonata_full_data import save_npz

class JointCalibration:
    def __init__(self, output, source_queries, anchors):
        q,basis,rank,covariances=joint_basis(source_queries,anchors)
        mapped=q@basis
        self.set_projection(basis,mapped,covariances)
        rng=np.random.default_rng(1702)
        probes=tuple(F.normalize(gpu(rng.standard_normal((12,w),dtype=np.float32)),dim=1)
                     for w in (512,768,256))
        weights=gpu(np.linspace(2.5,5.,12,dtype=np.float32))
        example=self.fuse(*probes,weights>0,weights)['JointV1Scores']
        for n,sl,gain in (('20',slice(0,20),.5**1.55),('200',slice(20,None),4.)):
            px,clip,native=(standardize(x@gpu(t[sl]).T) for x,t in zip(probes,source_queries))
            expected=px+gain*(.65*clip+.35*native)
            torch.testing.assert_close(example@self.queries[n].T,expected,atol=2e-4,rtol=2e-4)
        save_npz(output,rank=np.asarray(rank),basis=basis,query=mapped,
                 **{f'cov_{i}_{j}':x for i,panel in enumerate(covariances) for j,x in enumerate(panel)})

    def set_projection(self,basis,queries,covariances):
        self.transforms=[tuple(block.split((512,768,256),dim=0)) for block in gpu(basis).split(1536,dim=0)]
        self.covs=[tuple(gpu(x) for x in panel) for panel in covariances]
        mapped=gpu(queries)
        self.queries={'20':mapped[:20],'200':mapped[20:]}

    @classmethod
    def from_file(cls,path):
        instance=cls.__new__(cls)
        with np.load(path,allow_pickle=False) as z:
            covariance=[[z[f'cov_{i}_{j}'] for j in range(3)] for i in range(2)]
            instance.set_projection(z['basis'],z['query'],covariance)
        return instance

    def pixel_only(self, x):
        return self.project_source(x, 0)

    def project_source(self, x, source):
        return sum(score_whiten(x, v[source]) @ m[source] for m, v in zip(self.transforms, self.covs))

    def terms(self,x,oc,on,has):
        visual=(x,oc,on)
        terms=[]
        for matrices,covs in zip(self.transforms,self.covs):
            px,clip,native=(score_whiten(f,v)@m for f,v,m in zip(visual,covs,matrices))
            terms.append((px,(.65*clip+.35*native)*has[:,None]))
        (px20,reg20),(px200,reg200)=terms
        return px20+px200,reg20,reg200

    def fuse(self,x,oc,on,has,view_weight):
        pixel,reg20,reg200=self.terms(x,oc,on,has)
        return {
            'JointV1Scores':pixel + (.5**1.55)*reg20 + 4.*reg200,
            'JointViewScores':pixel + .45*reg20 + view_weight[:,None]*reg200,
        }

    def classify(self, features):
        return {n:(features@q.T).argmax(1).short().cpu().numpy() for n,q in self.queries.items()}
