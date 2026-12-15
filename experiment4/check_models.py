"""Check causal masking, padding invariance, and incremental GRU decoding."""
import torch
from models import build_model, parameter_count
torch.set_num_threads(2); torch.manual_seed(7)
src=torch.tensor([[2,9,10,3],[2,11,3,0]]); tgt=torch.tensor([[2,12,13],[2,14,15]])
counts={}
for name in ['rnn','transformer','rnn_attention']:
    model=build_model(name,8000,dropout=0).eval(); counts[name]=parameter_count(model)
    with torch.no_grad():
        logits=model(src,tgt); changed=tgt.clone(); changed[:,-1]=19
        torch.testing.assert_close(logits[:,:2],model(src,changed)[:,:2],atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(logits,model(torch.cat([src,torch.zeros(2,2,dtype=torch.long)],1),tgt),atol=1e-5,rtol=1e-5)
        state=model.encode(src)
        for j in range(3):
            step,state=model.decode_step(tgt[:,:j+1],state)
            torch.testing.assert_close(logits[:,j],step,atol=1e-5,rtol=1e-5)
        if name=='rnn_attention':
            _,a=model(src,tgt,return_attention=True)
            assert (a[1,:,3]==0).all()
            torch.testing.assert_close(a.sum(-1),torch.ones(2,3))
assert abs(counts['transformer']/counts['rnn']-1)<.1
print('Passed causal, padding, incremental decoding, attention normalization:',counts)
