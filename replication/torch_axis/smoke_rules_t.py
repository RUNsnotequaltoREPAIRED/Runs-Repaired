# -*- coding: utf-8 -*-
"""B 臂规则假设冒烟：每族一个最小修复候选，torch2 venv 重放实锤。
规则不能靠猜——每个变换先在目标端验证 rc=0，再进规则表。"""
import subprocess, sys

PY2 = r".\.venv_torch2\Scripts\python.exe"
PY1 = r".\.venv_torch1\Scripts\python.exe"


def run(py, code):
    r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=120)
    tail = (r.stderr or r.stdout or "").strip().split("\n")[-1][:150]
    return r.returncode, tail


CASES = [
    # (族名, 原始片段, 候选修复片段)
    ("cholesky-mig",
     "import torch\nA=torch.Tensor([[4,12,-16],[12,37,-43],[-16,-43,98]])\nprint(torch.cholesky(A))",
     "import torch\nA=torch.Tensor([[4,12,-16],[12,37,-43],[-16,-43,98]])\nprint(torch.linalg.cholesky(A))"),
    ("cholesky-mig-method",
     "import torch\nA=torch.Tensor([[4,12,-16],[12,37,-43],[-16,-43,98]])\nprint(A.cholesky())",
     "import torch\nA=torch.Tensor([[4,12,-16],[12,37,-43],[-16,-43,98]])\nprint(torch.linalg.cholesky(A))"),
    ("eig-mig",
     "import torch\nA=torch.rand(2,2)\nprint(torch.eig(A))",
     "import torch\nA=torch.rand(2,2)\nprint(torch.linalg.eigvals(A))"),
    ("eig-mig-vec",
     "import torch\nA=torch.rand(2,2)\nL,V=torch.eig(A,True)\nprint(L,V)",
     "import torch\nA=torch.rand(2,2)\nL,V=torch.linalg.eig(A)\nprint(L,V)"),
    ("symeig-mig",
     "import torch\nA=torch.randn(2,2)\nprint(torch.symeig(A))",
     "import torch\nA=torch.randn(2,2)\nprint(torch.linalg.eigvalsh(A))"),
    ("symeig-upper-del",
     "import torch\nA=torch.randn(2,2)\nprint(torch.Tensor.symeig(A,eigenvectors=True,upper=True))",
     "import torch\nA=torch.randn(2,2)\nprint(torch.linalg.eigh(A))"),
    ("lstsq-mig",
     "import torch\nB=torch.randn(10,20,requires_grad=True)\nA=torch.randn(10,10)\ntorch.lstsq(B,A)",
     "import torch\nB=torch.randn(10,20,requires_grad=True)\nA=torch.randn(10,10)\ntorch.linalg.lstsq(A,B)"),
    ("qr-mig",
     "import torch\nA=torch.randn(4,4)\nprint(torch.qr(A))",
     "import torch\nA=torch.randn(4,4)\nprint(torch.linalg.qr(A))"),
    ("matrix_rank-mig",
     "import torch\nx=torch.randn(3,3)\nprint(torch.matrix_rank(x))",
     "import torch\nx=torch.randn(3,3)\nprint(torch.linalg.matrix_rank(x))"),
    ("mask-bool",
     "import torch\nt=torch.arange(0,12).view(3,4)\nm=torch.tensor([[1,1,0,0],[0,0,1,1],[1,1,1,1]],dtype=torch.uint8)\nprint(t.masked_fill(m,-1))",
     "import torch\nt=torch.arange(0,12).view(3,4)\nm=torch.tensor([[1,1,0,0],[0,0,1,1],[1,1,1,1]],dtype=torch.uint8)\nprint(t.masked_fill(m.bool(),-1))"),
    ("masked_select-bool",
     "import torch\nt=torch.randn(3,4)\nm=torch.ones(3,4,dtype=torch.long)\nprint(t.masked_select(m))",
     "import torch\nt=torch.randn(3,4)\nm=torch.ones(3,4,dtype=torch.long)\nprint(t.masked_select(m.bool()))"),
    ("verbose-del",
     "import torch\nfrom torch.optim.lr_scheduler import ReduceLROnPlateau\nm=torch.nn.Linear(2,2)\no=torch.optim.SGD(m.parameters(),lr=0.1)\ns=ReduceLROnPlateau(o,verbose=True)\nprint('ok')",
     "import torch\nfrom torch.optim.lr_scheduler import ReduceLROnPlateau\nm=torch.nn.Linear(2,2)\no=torch.optim.SGD(m.parameters(),lr=0.1)\ns=ReduceLROnPlateau(o)\nprint('ok')"),
    ("sampler-ctor",
     "import torch\nfrom torch.utils.data import Sampler\ns=Sampler([1,2,3])\nprint('ok')",
     "import torch\nfrom torch.utils.data import Sampler\ns=Sampler()\nprint('ok')"),
    ("sparseadam-iter",
     "import torch\nx=torch.randn(3,3)\no=torch.optim.SparseAdam(x,lr=0.001)\nprint('ok')",
     "import torch\nx=torch.randn(3,3)\no=torch.optim.SparseAdam([x],lr=0.001)\nprint('ok')"),
    ("clipgrad-list",
     "import torch\nx=torch.randn(1,requires_grad=True)\ny=torch.randn(1,requires_grad=True)\ntorch.nn.utils.clip_grad_value_(x,0.5)\ntorch.nn.utils.clip_grad_value_(y,0.5)\nprint(x.grad,y.grad)",
     "import torch\nx=torch.randn(1,requires_grad=True)\ny=torch.randn(1,requires_grad=True)\ntorch.nn.utils.clip_grad_value_([x],0.5)\ntorch.nn.utils.clip_grad_value_([y],0.5)\nprint(x.grad,y.grad)"),
    ("stft-default",
     "import torch\nd=torch.randn(1,10)\nd.stft(n_fft=5)",
     "import torch\nd=torch.randn(1,10)\nd.stft(n_fft=5,return_complex=False)"),
    ("transformer-mask-bool",
     "import torch\nfrom torch.nn import TransformerDecoder,TransformerDecoderLayer\nsrc=torch.rand(10,32,512)\ntgt=torch.rand(20,32,512)\nmk=torch.ByteTensor(32,10).bernoulli_()\ndl=TransformerDecoderLayer(d_model=512,nhead=8)\ndec=TransformerDecoder(dl,num_layers=6)\nout=dec(tgt,memory=src,tgt_mask=None,memory_mask=None,tgt_key_padding_mask=None,memory_key_padding_mask=mk)\nprint(out.size())",
     "import torch\nfrom torch.nn import TransformerDecoder,TransformerDecoderLayer\nsrc=torch.rand(10,32,512)\ntgt=torch.rand(20,32,512)\nmk=torch.ByteTensor(32,10).bernoulli_()\ndl=TransformerDecoderLayer(d_model=512,nhead=8)\ndec=TransformerDecoder(dl,num_layers=6)\nout=dec(tgt,memory=src,tgt_mask=None,memory_mask=None,tgt_key_padding_mask=None,memory_key_padding_mask=mk.bool())\nprint(out.size())"),
]

print(f"{'family':26s} {'1.12 orig':>10s} {'2.14 orig':>10s} {'2.14 fixed':>10s}  fixed_tail")
for fam, orig, fixed in CASES:
    rc1, t1 = run(PY1, orig)
    rc2, t2 = run(PY2, orig)
    rc3, t3 = run(PY2, fixed)
    print(f"{fam:26s} {('OK' if rc1==0 else 'FAIL'):>10s} {('OK' if rc2==0 else 'FAIL'):>10s} "
          f"{('OK' if rc3==0 else 'FAIL'):>10s}  {t3 if rc3 else ''}")
    sys.stdout.flush()
