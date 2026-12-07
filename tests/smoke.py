"""Exercise the portable route on synthetic Llama and Qwen2 models."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from gguf import GGUFReader, GGUFWriter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from converter import digest
from bundle import MAGIC, inspect
from gpu import arguments as gpu_arguments
from gpu import require_gpu


def test_gpu_arguments():
    from types import SimpleNamespace
    empty=SimpleNamespace(gpu_layers=None,split_mode=None,main_gpu=None,tensor_split=None)
    assert gpu_arguments(empty)==[]
    full=SimpleNamespace(gpu_layers=20,split_mode="layer",main_gpu=1,tensor_split="1,2")
    assert gpu_arguments(full)==["--gpu-layers","20","--split-mode","layer",
                                 "--main-gpu","1","--tensor-split","1,2"]
    zero=SimpleNamespace(gpu_layers=0,split_mode=None,main_gpu=None,tensor_split=None)
    assert gpu_arguments(zero)==["--gpu-layers","0"]
    class Parser:
        def error(self,message):
            raise ValueError(message)
    cpu=SimpleNamespace(device="cpu",gpu_layers=20,split_mode=None,main_gpu=None,
                        tensor_split=None)
    try:
        require_gpu(Parser(),cpu)
    except ValueError as error:
        assert str(error)=="GPU options require --device cuda or --device gpu"
    else:
        raise AssertionError("GPU options were accepted for CPU inference")
    cuda=SimpleNamespace(device="cuda",gpu_layers=20,split_mode=None,main_gpu=None,
                         tensor_split=None)
    require_gpu(Parser(),cuda)
    gpu=SimpleNamespace(device="gpu",gpu_layers=20,split_mode=None,main_gpu=None,
                        tensor_split=None)
    require_gpu(Parser(),gpu)
    for invalid in (dict(gpu_layers=1001),dict(main_gpu=-1),
                    dict(tensor_split="1,,2"),dict(tensor_split="0,0")):
        values=dict(device="cuda",gpu_layers=None,split_mode=None,main_gpu=None,
                    tensor_split=None)
        values.update(invalid)
        bad=SimpleNamespace(**values)
        try:
            require_gpu(Parser(),bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid GPU option was accepted: {invalid}")


def test_devices_command():
    from types import SimpleNamespace
    from unittest.mock import patch
    import photon
    worker=ROOT/"photon-worker"
    with patch.object(photon.subprocess,"run") as run:
        run.return_value=SimpleNamespace(returncode=0)
        assert photon.devices_command(["--worker",str(worker)])==0
    assert run.call_args.args[0]==[str(worker.resolve()),"devices"]


def write(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def model(path,architecture,split=False,context=1024):
    builder=GGUFWriter(path,architecture,split_max_tensors=5 if split else 0,small_first_shard=split)
    width=32
    head=16
    ffn=64
    tokens=["<unk>","<s>","</s>"] + [f"<0x{i:02X}>" for i in range(256)] + ["▁"]
    size=len(tokens)
    builder.add_context_length(context)
    builder.add_embedding_length(width)
    builder.add_block_count(1)
    builder.add_feed_forward_length(ffn)
    builder.add_head_count(2)
    builder.add_head_count_kv(2)
    builder.add_rope_dimension_count(head)
    builder.add_rope_freq_base(10000)
    builder.add_layer_norm_rms_eps(1e-5)
    builder.add_tokenizer_model("llama")
    builder.add_token_list(tokens)
    builder.add_token_scores([0.0]*size)
    builder.add_token_types([2,3,3]+[6]*256+[1])
    builder.add_unk_token_id(0)
    builder.add_bos_token_id(1)
    builder.add_eos_token_id(2)
    builder.add_add_bos_token(True)
    if architecture=="qwen2":
        builder.add_chat_template(
            "{% if reasoning_effort is defined and reasoning_effort is not none and reasoning_effort != 'off' %}"
            "{{ raise_exception('unsupported reasoning effort') }}{% endif %}"
            "{% for message in messages %}{{ message.content }}\n{% endfor %}")
    rng=np.random.default_rng(7)
    for name,shape in {
        "token_embd.weight":(size,width),"output.weight":(size,width),
        "blk.0.attn_q.weight":(width,width),"blk.0.attn_k.weight":(width,width),
        "blk.0.attn_v.weight":(width,width),"blk.0.attn_output.weight":(width,width),
        "blk.0.ffn_gate.weight":(ffn,width),"blk.0.ffn_up.weight":(ffn,width),
        "blk.0.ffn_down.weight":(width,ffn),
    }.items():
        builder.add_tensor(name,rng.normal(0,.025,shape).astype(np.float32))
    for name in ("output_norm.weight","blk.0.attn_norm.weight","blk.0.ffn_norm.weight"):
        builder.add_tensor(name,np.ones(width,dtype=np.float32))
    if architecture=="qwen2":
        for name in ("attn_q.bias","attn_k.bias","attn_v.bias"):
            builder.add_tensor("blk.0."+name,np.zeros(width,dtype=np.float32))
    write(builder)


def test_sidecar(source,path):
    # This fixture tests loading and hierarchy execution. The values are
    # synthetic and provide no evidence about trained-model quality.
    writer=GGUFWriter(path,"photon_hiergen")
    writer.add_string("photon.source_sha256",digest(source))
    for name,value in {"chunk_size":8,"prompt_tail_tokens":4,"prefix_tokens":2,
                       "rank":2,"training_steps":1}.items():
        writer.add_uint32("photon."+name,value)
    values={
        "chunk_weights":np.full(8,1/8,dtype=np.float32),
        "chunk_down":np.zeros((2,128),dtype=np.float32),
        "chunk_up":np.zeros((32,2),dtype=np.float32),
        "converter_down":np.zeros((2,32),dtype=np.float32),
        "converter_up":np.zeros((64,2),dtype=np.float32),
        "converter_gate":np.ones((2,32),dtype=np.float32),
        "converter_bias":np.zeros((2,32),dtype=np.float32),
        "embedding_rms":np.array([.025],dtype=np.float32),
    }
    for key,value in values.items():
        writer.add_tensor("photon."+key,value)
    write(writer)


def check_calibrated(packaged,cache):
    calibration=packaged["calibration"]
    assert np.isfinite(calibration["validation_nll_initial"])
    assert np.isfinite(calibration["validation_nll_final"])
    assert calibration["validation_nll_final"]<=calibration["validation_nll_initial"]
    sidecar=GGUFReader(next(cache.glob("*/hierarchy.gguf")))
    tensors={tensor.name:tensor.data for tensor in sidecar.tensors}
    for data in tensors.values():
        assert np.isfinite(data).all()
    weights=tensors["photon.chunk_weights"]
    assert (weights>=0).all() and abs(float(weights.sum(dtype=np.float64))-1.0)<1e-4
    assert float(tensors["photon.embedding_rms"].reshape(-1)[0])>0
    assert (tensors["photon.converter_gate"]>0).any()


def cmd(*args,input=None,success=True):
    p=subprocess.run([sys.executable,str(ROOT/"converter.py"),*map(str,args)],input=input,
                     text=True,capture_output=True,timeout=45)
    assert (p.returncode==0)==success,(p.stdout,p.stderr)
    return p


def main():
    test_gpu_arguments()
    test_devices_command()
    with tempfile.TemporaryDirectory() as temporary:
        directory=Path(temporary)
        cases={}
        for architecture in ("llama","qwen2"):
            case=directory/architecture
            case.mkdir()
            source=case/"base.gguf"
            sidecar=case/"extra.gguf"
            bundle=case/"model.photon"
            # A short context exercises tokenizer-aware sizing of the automatic corpus.
            model(source,architecture,context=128 if architecture=="qwen2" else 2048)
            test_sidecar(source,sidecar)
            assert json.loads(cmd("inspect",source).stdout)["architecture"]==architecture
            cmd("convert",source,bundle)
            with bundle.open("rb") as stream:
                original=inspect(stream)[0]["runtime"]
            assert original["source"]["architecture"]==architecture
            prompt="Read this inventory note and state which package arrived."
            if architecture=="llama":
                prompt*=24  # Cross a full batch of 128 coarse states.
            output=json.loads(cmd("run",bundle,"--max-tokens",4,
                "--bundle-cache",case/"cache",
                input=prompt).stdout)
            assert output["mode"]=="hiergen" and output["prefill_chunks"]>1
            if architecture=="llama":
                assert output["prefill_chunks"]>128
            assert len(output["tokens"])>0
            cmd("convert",source,bundle,success=False)
            auto=case/"autopack"
            source_without_weights=case/"calibration-input"
            source_without_weights.mkdir()
            auto_source=source_without_weights/source.name
            auto_source.write_bytes(source.read_bytes())
            launch=[sys.executable,str(ROOT/"shino-engine"),str(auto_source),"--output-dir",str(auto)]
            result=subprocess.run(launch,text=True,capture_output=True,timeout=120,check=True)
            packed=Path(result.stdout.strip())
            with packed.open("rb") as stream:
                assert stream.read(8)==MAGIC
                stream.seek(0)
                packaged=inspect(stream)[0]["runtime"]
            assert packaged["calibration"]["train_examples"]==8
            assert packaged["calibration"]["validation_examples"]==4
            assert "Shino Engine>" not in result.stdout
            assert list(auto.resolve().iterdir())==[packed]
            cache=auto/"unpacked"
            chat=[sys.executable,str(ROOT/"shino-engine"),"chat"]
            p=subprocess.run([*chat,str(packed),
                "--bundle-cache",str(cache),"--prompt","Read the document.","--max-tokens","4"],
                text=True,capture_output=True,timeout=60,check=True)
            assert "Shino Engine>" in p.stdout
            check_calibrated(packaged,cache)
            legacy=case/"model.json"
            legacy.write_text(json.dumps(original))
            for invalid in (source,legacy):
                refused=subprocess.run([*chat,str(invalid),"--prompt","test"],
                                       text=True,capture_output=True,timeout=20)
                assert refused.returncode!=0 and "must be a .photon file" in refused.stderr
                assert "must be a .photon file" in cmd("run",invalid,success=False).stderr
            impersonator=case/"legacy.photon"
            impersonator.write_bytes(legacy.read_bytes())
            assert "invalid PHOTON" in cmd("run",impersonator,success=False).stderr
            bad=auto/"corrupt.photon"
            data=packed.read_bytes()
            bad.write_bytes(data[:-1]+bytes([data[-1]^1]))
            damaged=subprocess.run([*chat,str(bad),
                "--bundle-cache",str(auto/"corrupt-cache"),"--prompt","test"],
                text=True,capture_output=True,timeout=20)
            assert damaged.returncode!=0 and "fingerprint mismatch" in damaged.stderr
            cached=next(cache.glob("*/base.gguf"))
            with cached.open("ab") as stream:
                stream.write(b"corrupt")
            assert "cached PHOTON payload fingerprint mismatch" in cmd(
                "run",packed,"--bundle-cache",cache,success=False).stderr
            cases[architecture]=(source,sidecar,bundle)
            print(architecture,original["compatibility"],output["prefill_chunks"])
        source,_,bundle=cases["llama"]
        split=directory/"split"
        split.mkdir()
        model(split/"split.gguf","llama",split=True)
        shards=sorted(split.glob("*.gguf"))
        assert len(shards)>2 and len(GGUFReader(shards[0]).tensors)==0
        split_layout=json.loads(cmd("inspect",shards[-1]).stdout)
        assert split_layout["shards"]==len(shards) and split_layout["embedding_shape"]==[32,260]
        packed=split/"native.photon"
        cmd("convert",shards[-1],packed,"--calibration-backend","native","--steps","1")
        cache=split/"cache"
        result=json.loads(cmd("run",packed,"--bundle-cache",cache,"--max-tokens","4",
                              input="Read the inventory and confirm the package code. "*16).stdout)
        assert result["mode"]=="hiergen" and result["prefill_chunks"]>1 and result["tokens"]
        merged=GGUFReader(next(cache.glob("*/base.gguf")))
        original_tensors={tensor.name:tensor for tensor in GGUFReader(source).tensors}
        assert len(merged.tensors)==len(original_tensors) and merged.get_field("split.count") is None
        for tensor in merged.tensors:
            original=original_tensors[tensor.name]
            assert tensor.tensor_type==original.tensor_type and np.array_equal(tensor.data, original.data)
        with packed.open("rb") as stream:
            native_runtime=inspect(stream)[0]["runtime"]
        assert native_runtime["calibration"]["backend"]=="native"
        check_calibrated(native_runtime,cache)
        shards[1].unlink()
        assert "missing GGUF shard" in cmd("inspect",shards[0],success=False).stderr
        wrong=cases["qwen2"][1]
        result=cmd("convert",source,directory/"wrong.photon","--sidecar",wrong,success=False)
        assert "SHA-256" in result.stderr and not (directory/"wrong.photon").exists()
        assert "must end in .photon" in cmd("convert",source,directory/"legacy.json",success=False).stderr
        with source.open("ab") as stream:
            stream.write(b"changed")
        assert cmd("run",bundle,"--bundle-cache",directory/"self-contained",
                   input="Read the document.").returncode==0
        encoder=directory/"encoder.gguf"
        writer=GGUFWriter(encoder,"clip")
        writer.add_tensor("vision.weight",np.ones((2,2),dtype=np.float32))
        write(writer)
        assert json.loads(cmd("inspect",encoder).stdout)["architecture"]=="clip"
        cmd("convert",encoder,directory/"encoder.photon",success=False)
        assert not (directory/"encoder.photon").exists()


if __name__=="__main__":
    main()
