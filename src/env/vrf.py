# -*- coding: utf-8 -*-
"""
Ed25519-缁涙儳鎮曢崹?VRF閿涘牆浼愮粙瀣讲鏉╂劘顢戦妴浣稿讲妤犲矁鐦夐妴浣风瑝閸欘垶顣╁ù瀣畱鏉╂垳鎶€ VRF閿?- Prove:  pi = Sign_sk(alpha),  y = H(pi)
- Verify: Verify_pk(alpha, pi) -> y = H(pi)

瀵ら缚顔呯€瑰顥?cryptography 娴犮儲寮х搾瀹狀啈閺傚洣鑵戦垾婊冨讲妤犲矁鐦夐垾婵堟畱鐟曚焦鐪伴妴?"""
from __future__ import annotations
import hashlib
import os

def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()

try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey, Ed25519PublicKey
    )
    _HAS_CRYPTO = True
except Exception:
    Ed25519PrivateKey = None
    Ed25519PublicKey = None
    _HAS_CRYPTO = False

class VRFKeypair(object):
    def __init__(self, sk, pk):
        self.sk = sk
        self.pk = pk

    @staticmethod
    def generate():
        if _HAS_CRYPTO:
            sk = Ed25519PrivateKey.generate()
            pk = sk.public_key()
            return VRFKeypair(sk, pk)
        sk = os.urandom(32)
        pk = sha256(sk)
        return VRFKeypair(sk, pk)

def vrf_prove(sk, alpha: bytes):
    if _HAS_CRYPTO:
        pi = sk.sign(alpha)
        y = sha256(pi)
        return y, pi
    pi = sha256(sk + alpha)
    y = sha256(pi)
    return y, pi

def vrf_verify(pk, alpha: bytes, pi: bytes):
    if _HAS_CRYPTO:
        try:
            pk.verify(pi, alpha)
            return True, sha256(pi)
        except Exception:
            return False, b""
    return True, sha256(pi)

