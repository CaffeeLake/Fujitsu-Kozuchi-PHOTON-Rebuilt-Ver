"""Fit only the PHOTON sidecar on labelled text with a frozen GGUF backbone."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM
from calibration_data import TorchBackendUnavailable, examples, tokenize, write_sidecar


class Hierarchy(nn.Module):
    def __init__(self,width,chunk,prefix,rank,scale):
        super().__init__()
        self.width,self.chunk,self.prefix=width,chunk,prefix
        self.register_buffer("scale",torch.tensor(scale))
        self.chunk_weights=nn.Parameter(torch.linspace(-.5,.5,chunk))
        self.salience=nn.Parameter(torch.zeros(width))
        self.chunk_down=nn.Linear(4*width,rank,bias=False)
        self.chunk_up=nn.Linear(rank,width,bias=False)
        self.converter_down=nn.Linear(width,rank,bias=False)
        self.converter_up=nn.Linear(rank,prefix*width,bias=False)
        self.converter_gate=nn.Parameter(torch.ones(prefix,width))
        self.converter_bias=nn.Parameter(torch.zeros(prefix,width))
        nn.init.zeros_(self.chunk_up.weight)
        nn.init.zeros_(self.converter_up.weight)

    @staticmethod
    def unit(x):
        x=x.float()
        return x*x.square().mean(-1,keepdim=True).clamp_min(1e-12).rsqrt()

    def summarize(self,chunks,partial):
        chunks=chunks.float()
        logits=self.chunk_weights+chunks@self.salience/(self.scale*self.width**.5)
        if partial:
            logits=logits.clone()
            logits[0,:self.chunk-partial]=-torch.inf
        mean=(logits.softmax(-1).unsqueeze(-1)*chunks).sum(-2)
        pooled=chunks.reshape(-1,4,self.chunk//4,self.width).mean(-2).flatten(-2)
        return self.scale*self.unit(mean+self.chunk_up(self.chunk_down(pooled)))

    def condition(self,parent):
        parent=self.unit(parent)
        correction=self.converter_up(self.converter_down(parent)).reshape(self.prefix,self.width)
        return self.scale*(parent.unsqueeze(0)*self.converter_gate+correction+self.converter_bias)


def teacher_targets(model,rows,chunk,tail,device,max_cache_bytes=256<<20):
    output=model.get_output_embeddings()
    vocab=output.weight.shape[0] if output is not None else model.get_input_embeddings().weight.shape[0]
    needed=sum((len(r["ids"])-(r["prompt_tokens"]-(tail if tail else r["prompt_tokens"]%chunk)))*vocab*2 for r in rows)
    if needed>max_cache_bytes:
        return None
    targets=[]
    with torch.no_grad():
        for row in rows:
            ids=torch.tensor(row["ids"],device=device)
            offset=row["prompt_tokens"]
            archived=offset-(tail if tail else offset%chunk)
            logits=model(input_ids=ids[:-1][None],use_cache=False).logits[0,archived-1:]
            targets.append(logits.detach().clamp(-65000,65000).to("cpu",dtype=torch.float16))
    return targets


def nll(model,hierarchy,row,tail,device,teacher=None):
    ids=torch.tensor(row["ids"],device=device)
    with torch.no_grad():
        embeddings=model.get_input_embeddings()(ids)
    offset=row["prompt_tokens"]
    chunk=hierarchy.chunk
    initial_tail=tail if tail else offset%chunk
    start_archived=offset-initial_tail
    archived=start_archived
    partial=archived%chunk
    current=embeddings[archived:offset]
    position=offset
    if teacher is not None and not isinstance(teacher,torch.Tensor):
        with torch.no_grad():
            teacher=model(input_ids=ids[:-1][None],use_cache=False).logits[0,start_archived-1:].detach()
    loss=embeddings.new_zeros((),dtype=torch.float32)
    kl=embeddings.new_zeros((),dtype=torch.float32)
    kl_tokens=0
    while position<len(ids):
        archive=embeddings[:archived]
        if partial:
            archive=F.pad(archive,(0,0,chunk-partial,0))
        summary=hierarchy.summarize(archive.reshape(-1,chunk,hierarchy.width),partial).to(embeddings.dtype)
        parent=model.base_model(inputs_embeds=summary[None],use_cache=False).last_hidden_state[0,-1]
        local=hierarchy.condition(parent).to(embeddings.dtype)
        room=chunk+tail-len(current)
        count=min(len(ids)-position,room)
        inputs=torch.cat((local,current,embeddings[position:position+count-1]),dim=0)
        all_logits=model(inputs_embeds=inputs[None],use_cache=False).logits[0]
        predictions=all_logits[-count:]
        loss=loss+F.cross_entropy(predictions.float(),ids[position:position+count],reduction="sum")
        if teacher is not None:
            student=all_logits[hierarchy.prefix-1:].float()
            ref=teacher[archived-start_archived:position+count-start_archived].to(device=device,dtype=torch.float32)
            kl=kl+F.kl_div(F.log_softmax(student,dim=-1),F.log_softmax(ref,dim=-1),log_target=True,reduction="sum")
            kl_tokens+=student.shape[0]
        position+=count
        if position<len(ids):
            archived+=chunk
            current=embeddings[archived:position]
    ce=loss/(len(ids)-offset)
    return ce+kl/kl_tokens if teacher is not None else ce


def evaluate(model,hierarchy,rows,tail,device):
    with torch.no_grad():
        return sum(nll(model,hierarchy,row,tail,device).item() for row in rows)/len(rows)


def export(module,path,source,config,audit):
    tensors={}
    for key,value in module.state_dict().items():
        if key=="scale":
            tensors["embedding_rms"]=value.detach().cpu().float().numpy().reshape(1)
        else:
            value=value.softmax(-1) if key=="chunk_weights" else value
            tensors[key.removesuffix(".weight")]=value.detach().cpu().float().numpy()
    write_sidecar(path,source,config,audit,tensors)


def train(args,source,source_sha,path):
    names=("chunk_size","prefix_tokens","rank","prompt_tail_tokens","training_steps")
    config=dict(zip(names,(args.chunk,args.prefix,args.rank,args.tail,args.steps),strict=True))
    if not (4<=args.chunk<=2048 and args.chunk%4==0 and 2<=args.prefix<=32 and
            1<=args.rank<=256 and 0<=args.tail<args.chunk and 1<=args.steps and args.lr>0):
        raise ValueError("invalid calibration dimensions or optimizer settings")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.manual_seed(42)
    train_raw,eval_raw=examples(args.train),examples(args.validation)
    if {r["prompt"] for r in train_raw}&{r["prompt"] for r in eval_raw}:
        raise ValueError("the calibration and validation prompts must be distinct")
    training=tokenize(args.worker,source,train_raw,args.calibration_max_tokens,args.chunk)
    validation=tokenize(args.worker,source,eval_raw,args.calibration_max_tokens,args.chunk)
    try:
        model=AutoModelForCausalLM.from_pretrained(str(source.parent),
            gguf_file=source.name,local_files_only=True,dtype=torch.float32)
    except (OSError,ValueError,NotImplementedError,KeyError) as error:
        raise TorchBackendUnavailable(f"the installed training backend cannot load {source.name}: {error}") from error
    device=torch.device(args.calibration_device)
    model=model.to(device).requires_grad_(False).eval()
    embeddings=model.get_input_embeddings().weight
    indices=torch.linspace(0,len(embeddings)-1,min(512,len(embeddings)),device=embeddings.device).long()
    scale=embeddings[indices].float().square().mean().sqrt().item()
    if not np.isfinite(scale) or scale<=0:raise ValueError("invalid input embedding scale")
    hierarchy=Hierarchy(embeddings.shape[1],args.chunk,args.prefix,args.rank,scale).to(device)
    before=evaluate(model,hierarchy,validation,args.tail,device)
    if not np.isfinite(before):raise ValueError("non-finite held-out calibration metric")
    best_nll,best_gain=before,1.0
    best_state={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()}
    for gain in (0.1,0.3):
        with torch.no_grad():
            hierarchy.converter_gate.fill_(gain)
        score=evaluate(model,hierarchy,validation,args.tail,device)
        if np.isfinite(score) and score<best_nll:
            best_nll,best_gain=score,gain
            best_state={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()}
    with torch.no_grad():
        hierarchy.converter_gate.fill_(best_gain)
    teachers=teacher_targets(model,training,args.chunk,args.tail,device)
    optimizer=torch.optim.AdamW(hierarchy.parameters(),lr=args.lr,weight_decay=0.0)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.steps,eta_min=0.1*args.lr)
    eval_every=max(1,args.steps//4)
    for index in range(args.steps):
        optimizer.zero_grad()
        row=training[index%len(training)]
        target=True if teachers is None else teachers[index%len(training)]
        loss=nll(model,hierarchy,row,args.tail,device,teacher=target)
        if not torch.isfinite(loss):raise ValueError("non-finite calibration loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(hierarchy.parameters(),1.0)
        optimizer.step()
        scheduler.step()
        if (index+1)%eval_every==0 or index+1==args.steps:
            score=evaluate(model,hierarchy,validation,args.tail,device)
            if np.isfinite(score) and score<best_nll:
                best_nll=score
                best_state={k:v.detach().cpu().clone() for k,v in hierarchy.state_dict().items()}
    hierarchy.load_state_dict({k:v.to(device) for k,v in best_state.items()})
    after=best_nll
    audit={"validation_nll_initial":before,"validation_nll_final":after,
           "train_examples":len(training),"validation_examples":len(validation),"seed":42}
    if not np.isfinite(after):
        raise ValueError("non-finite held-out calibration metric")
    for label,file in (("train",args.train),("validation",args.validation)):
        with file.open("rb") as stream:audit[label+"_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
    export(hierarchy,path,source_sha,config,audit)
    return audit
