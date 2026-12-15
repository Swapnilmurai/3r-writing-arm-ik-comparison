"""test_cert_regression.py -- cert_core.py must reproduce the published Table 1 (polar rows).

Published values (interval_cert.py, Zenodo 10.5281/zenodo.24333358), old arm 18/12/7 cm,
limits q1 in (0, 180), q2 in (-180, 0), q3 in (-90, 90) deg:
    R0, polar                     True   86 leaves  depth 13
    RL, polar                     True   45 leaves  depth  9
    RL, continuous +/-1% links    True 14619 leaves depth 35

Run:  python test_cert_regression.py          (about 30 s)
"""
from fractions import Fraction as F

from cert_core import ArmSpec, certify, rect, replay, with_links

OLD = ArmSpec(L=(F(18), F(12), F(7)), q_lo_deg=(F(0), F(-180), F(-90)), q_hi_deg=(F(180), F(0), F(90)))
R0 = rect("20.573", "31.863", "-11.726", "18.462")
RL = rect("20.873", "31.563", "-11.426", "18.162")
P = F(1, 100)
CASES = [("R0, polar", R0, (True, 86, 13)),
         ("RL, polar", RL, (True, 45, 9)),
         ("RL, continuous +/-1% links", with_links(RL, [(l * (1 - P), l * (1 + P)) for l in OLD.L]), (True, 14619, 35))]

if __name__ == "__main__":
    all_ok = True
    for name, box, (ok_ref, n_ref, d_ref) in CASES:
        ok, leaves, depth = certify(box, OLD, dps=30)
        rp = replay(box, leaves, OLD, dps=40) if ok else False
        match = (ok, len(leaves), depth) == (ok_ref, n_ref, d_ref) and rp
        all_ok &= match
        print(f"{name:30s} ok={ok} leaves={len(leaves):6d} depth={depth:3d} replay@40={rp}   "
              f"published: {ok_ref} {n_ref} {d_ref}   {'MATCH' if match else 'MISMATCH'}")
    print("REGRESSION:", "PASS" if all_ok else "FAIL")
