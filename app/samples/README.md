# Sample images

`synthetic_fingerA_1.png` and `synthetic_fingerA_2.png` are two impressions of the same
synthetic finger, made by `src/synthetic.py`. They're here so the demo can be clicked
through (enroll, verify, leak, revoke, re-enroll) without redistributing SOCOFing images.

There used to be a second synthetic finger as well. I removed it because it gave a
misleading result: the model was trained only on real prints, and to it every synthetic
print looks much the same. Two different synthetic fingers score around 0.7 to 0.8, which
is above the decision threshold, while two real prints of different fingers score around
0.02 on average. No synthetic generator I tried fixed that (including a ridge-growing one
that looks a lot more like a real print).

To try an impostor, upload two real prints of different fingers, for example from your
own SOCOFing download (`Real/` folder).
