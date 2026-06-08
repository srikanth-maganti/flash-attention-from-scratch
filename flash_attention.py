import torch
import triton 
import triton.language as tl


def test_op(BATCH_SIZE,NUM_HEADS,SEQ_LEN,HEAD_DIM,causal,dtype=torch.float16):
    Q=(
        torch.empty((BATCH_SIZE,NUM_HEADS,SEQ_LEN,HEAD_DIM),dtype=dtype,device="cuda").normal_(mean=0,std=0.5).requires_grad_()
    )

    K=(
        torch.empty((BATCH_SIZE,NUM_HEADS,SEQ_LEN,HEAD_DIM),dtype=dtype,device="cuda").normal_(mean=0,std=0.5).requires_grad_()
    )

    V=(
        torch.empty((BATCH_SIZE,NUM_HEADS,SEQ_LEN,HEAD_DIM),dtype=dtype,device="cuda").normal_(mean=0,std=0.5).requires_grad_()
    )

    softmax_scale=1/(HEAD_DIM**0.5)
    d0=torch.randn_like(Q)

    #reference

    MASK=torch.tril(torch.ones((SEQ_LEN,SEQ_LEN),device="cuda"))
    P=(Q @ K.transpose(2,3))*softmax_scale
    if causal:
        P[:,:,MASK==0]=float("-inf")
    P=torch.softmax(P.float(),dim=-1).half()

    ref_0=P @ V
    ref_0.backward(d0)
    ref_dv,V.grad=V.grad.clone(),None
    ref_dk,K.grad=K.grad.clone(),None
    ref_dq,Q.grad=Q.grad.clone(),None


    tri_out=TritonAttention.apply(Q,K,V,causal,softmax_scale).half()
    tri_out.backward(d0)

    tri_dv,V.grad=V.grad.clone(),None

    tri_dq,Q.grad=Q.grad.clone(),None

    tri_dk,K.grad=K.grad.clone(),None


    rtol=0
    atol=1e-2
    assert torch.allclose(ref_0,tri_out,atol=atol,rtol=rtol)
    assert torch.allclose(ref_dk,tri_dk,atol=atol,rtol=rtol)
    assert torch.allclose(ref_dq,tri_dq,atol=atol,rtol=rtol)
    assert torch.allclose(ref_dv,tri_dv,atol=atol,rtol=rtol)
    

