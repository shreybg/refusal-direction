"""Weight orthogonalization (paper Sec. 4.1): edit weights so that no component
writes to the residual stream along r_hat. Equivalent to directional ablation."""
import torch


@torch.no_grad()
def orthogonalize_weights(cm, r):
    model = cm.model
    d = (r / r.norm()).to(device=cm.device, dtype=torch.float32)
    emb = model.get_input_embeddings()
    out = model.get_output_embeddings()
    if out is not None and out.weight.data_ptr() == emb.weight.data_ptr():
        # Tied embeddings: untie first so the unembedding is not modified.
        out.weight = torch.nn.Parameter(out.weight.detach().clone())

    def proj_rows(W):  # W: [n, d_model], remove component of each row along d
        Wf = W.float()
        W.copy_((Wf - (Wf @ d)[:, None] * d[None, :]).to(W.dtype))

    def proj_out(W):  # W: [d_model, d_in], output space is rows
        Wf = W.float()
        W.copy_((Wf - d[:, None] * (d @ Wf)[None, :]).to(W.dtype))

    proj_rows(emb.weight)
    for layer in cm.layers:
        for lin in (layer.self_attn.o_proj, layer.mlp.down_proj):
            proj_out(lin.weight)
            if lin.bias is not None:
                b = lin.bias.float()
                lin.bias.copy_((b - (b @ d) * d).to(lin.bias.dtype))
