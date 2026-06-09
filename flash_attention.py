import torch
import triton 
import triton.language as tl
class TritonAttention(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx,Q,K,V,causal,softmax_scale):
        BATCH_SIZE,NUM_HEADS,SEQ_LEN,HEAD_DIM=Q.shape
        HEAD_DIM_Q,HEAD_DIM_K,HEAD_DIM_V=Q.shape[-1],K.shape[-1],V.shape[-1]

        assert HEAD_DIM_K==HEAD_DIM_Q and HEAD_DIM_Q==HEAD_DIM_V

        O=torch.empty_like(Q)

        stage=3 if causal else 1

        grid=lambda args(torch.cdiv(SEQ_LEN,args["BATCH_SIZE_Q"]),BATCH_SIZE*NUM_HEADS,1)
        
        M = torch.empty(
            (BATCH_SIZE, NUM_HEADS, SEQ_LEN), device=Q.device, dtype=torch.float32
        )


        _attn_forward[grid](
           Q=Q,
           K=K,
           V=V,
           softmax_scale=softmax_scale,

           M=M,
           O=O,
           stride_batch=Q.stride(0),
           stride_head=Q.stride(1),
           stride_seq=Q.stride(2),
           stride_dim=Q.stride(3),
           BATCH_SIZE=BATCH_SIZE,
           NUM_HEADS=NUM_HEADS,
           SEQ_LEN=SEQ_LEN,
           HEAD_DIM=HEAD_DIM,
           STAGE=stage,
           
        )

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
    

